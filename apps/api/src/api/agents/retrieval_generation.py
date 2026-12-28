from qdrant_client import QdrantClient
from fastembed import TextEmbedding
from langsmith import traceable, get_current_run_tree
from pydantic import BaseModel,Field
import instructor
import groq
import numpy as np 
from qdrant_client.models import Filter,MatchValue,FieldCondition,Document,Prefetch,FusionQuery
from api.agents.utils.prompt_management import prompt_template_config




class RAGUsedContext(BaseModel):
    id: str = Field(description="The ID of the item used to answer the question.")
    description: str|None = Field(description="Short description of the item used to answer the question.")


class RAGGenerationResonse(BaseModel):
    answer: str = Field(description="The answer to the question")
    references: list[RAGUsedContext] = Field(description="List of items used to answer the question with id and description.")




# this function creates embeddidngs 
@traceable(
        name='Embed Query',
        run_type='embedding',
        metadata={'ls_provider':'google','ls_model_name':'gemini-embedding-2'}
    )
def create_embeddings(model,query):
    embeddings_generator = model.embed([query])
    embeddings_list = list(embeddings_generator)

    
    #we can also add metadat inside running function this will give us token usage info
    # token_count = client.models.count_tokens(model=model,contents=content)

    # current_run=get_current_run_tree()
    # if current_run:
    #     current_run.metadata['usage_metadata'] = {
    #         "input_tokens": token_count.total_tokens
       
    #     }
    return embeddings_list[0]



# this function performs the vector serach and return top k points
@traceable(name='Retrieve data',run_type='retriever')
def retrieve_data(query_embedding,query, qdrant_client, k):
   
   
   results = qdrant_client.query_points(
      collection_name="Amazon-items-collection-02-hybrid-search",
      prefetch = [
         Prefetch(
            query=query_embedding,
            using="BAAI-bge-small-en-v1.5",
            limit=20
         ),
         Prefetch(
            query=Document(
            text=query,
            model="qdrant/bm25"
            ),
            using='bm25',
            limit=20
         )
      ],
      query=FusionQuery(fusion='rrf'),
      limit=k,

  
   ) 

   retrieved_context_ids = []
   retrieved_context = []
   similarity_scores = []
   retrieved_context_ratings = []

   for result in results.points:
      retrieved_context_ids.append(result.payload['parent_asin'])
      retrieved_context.append(result.payload['description'])
      retrieved_context_ratings.append(result.payload['average_rating'])
      similarity_scores.append(result.score)


   return {
   "retrieved_context_ids": retrieved_context_ids,
   "retrieved_context" : retrieved_context,
   "retrieved_context_ratings" : retrieved_context_ratings,
   "similarity_scores" : similarity_scores
}



@traceable(name='Format Retrived Context',run_type='prompt')
def process_context(context):
    formatted_context = ""

    for id, chunk, rating in zip(
        context['retrieved_context_ids'],
        context['retrieved_context'],
        context['retrieved_context_ratings']
    ):
        formatted_context += f"- ID: {id}, ratings: {rating}, description: {chunk}\n"

    return formatted_context



@traceable(name='Build Prompt',run_type='prompt')
def build_prompt(preprocessed_context,question):
    template = prompt_template_config(r"/app/apps/api/src/api/agents/prompts/retrieval-genreation.yaml", "retrieval-generation")
    prompt = template.render(preprocessed_context=preprocessed_context,question=question)

    return prompt 



@traceable(
        name='Generate Answer',
        run_type='llm',
        metadata={'ls_provider':'groq','ls_model_name':'openai/gpt-oss-120b'}
    )
def generate_answer(prompt):
    instructor_client = instructor.from_groq(groq.Groq()) 
    response, raw_response = instructor_client.chat.completions.create_with_completion(
    model='openai/gpt-oss-120b',
    messages=[{'role':'system','content':prompt}],
    reasoning_effort='low',
    response_model=RAGGenerationResonse,
    max_retries=5
    ) 

    current_run =  get_current_run_tree()

    if current_run:
        current_run.metadata["usage_metadata"]={
            "input_token": raw_response.usage.prompt_tokens,
            "output_tokens": raw_response.usage.completion_tokens,
            "total_tokens": raw_response.usage.total_tokens
        }

    return response



@traceable(name='Rag Pipeline')
def rag_pipeline(query,qdrant_client,k):
    model = TextEmbedding()
    embeddings = create_embeddings(model,query)
   
    retrieved_context = retrieve_data(embeddings,query ,qdrant_client,k)
    preprocessed_context = process_context(retrieved_context)
    prompt = build_prompt(preprocessed_context,query)
    answer = generate_answer(prompt)

    final_result = {
        "answer": answer.answer,
        "references": answer.references,
        "question": query,
        "retrieved_context_ids": retrieved_context["retrieved_context_ids"],
        "retrieved_context": retrieved_context["retrieved_context"],
        "similarity_scores": retrieved_context["similarity_scores"]
    }

    return final_result




def rag_pipeline_wrapper(query,k=5):
    qdrant_client = QdrantClient(url='http://qdrant:6333')

    result = rag_pipeline(query ,qdrant_client, k)
    used_context = []
    dummy_vector = np.zeros(384).tolist()

    for item in result.get('references',[]):
        payload = qdrant_client.query_points(
            collection_name="Amazon-items-collection-02-hybrid-search",
            query=dummy_vector,
            limit=1,
            using="BAAI-bge-small-en-v1.5",
            with_payload=True,
            query_filter=Filter(
                must=[
                    FieldCondition(
                        key='parent_asin',
                        match=MatchValue(value=item.id)
                    )
                ]
            )
        ).points[0].payload
        image_url=payload.get("image")
        price=payload.get('price')
        description=item.description or payload.get("description") or "Description unavailable"
        if image_url:
            used_context.append({
             "image_url": image_url,
             "price": price,
             "description": description
        })

    return{
        'answer': result['answer'],
        'used_context': used_context
    } 


    


