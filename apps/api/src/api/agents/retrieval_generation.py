from qdrant_client import QdrantClient
from groq import Groq
import os 
from google import genai 
from langsmith import traceable, get_current_run_tree


# this function creates embeddidngs 
@traceable(
        name='Embed Query',
        run_type='embedding',
        metadata={'ls_provider':'google','ls_model_name':'gemini-embedding-2'}
    )
def create_embeddings(model,content):
    client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
    result = client.models.embed_content(
        model=model,
        contents=content
    )
    embedding = result.embeddings[0].values

    #we can also add metadat inside running function this will give us token usage info
    token_count = client.models.count_tokens(model=model,contents=content)

    current_run=get_current_run_tree()
    if current_run:
        current_run.metadata['usage_metadata'] = {
            "input_tokens": token_count.total_tokens
       
        }


   
    return embedding


# this function performs the vector serach and return top k points
@traceable(name='Retrieve data',run_type='retriever')
def retrieve_data(query_embedding, qdrant_client, k):
   
   results = qdrant_client.query_points(
      collection_name="Amazon-itmes-collections",
      query=query_embedding,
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
    prompt = f"""
You are a shopping assistant that can asnwer questions about the products in stock.
Your will be given a question and list of context.

Instructions:
- You need to answer the question based on the provided context only.

Context:
{preprocessed_context}

Question:
{question}

"""

    return prompt 

@traceable(
        name='Generate Answer',
        run_type='llm',
        metadata={'ls_provider':'groq','ls_model_name':'openai/gpt-oss-120b'}
    )
def generate_answer(prompt):
    client = Groq(api_key=os.getenv("GROQ_API_KEY"))
    response = client.chat.completions.create(
    model='openai/gpt-oss-120b',
    messages=[{'role':'system','content':prompt}],
    reasoning_effort='low'
    ) 

    current_run =  get_current_run_tree()

    if current_run:
        current_run.metadata["usage_metadata"]={
            "input_token": response.usage.prompt_tokens,
            "output_tokens": response.usage.completion_tokens,
            "total_tokens": response.usage.total_tokens
        }

    return response.choices[0].message.content

@traceable(name='Rag Pipeline')
def rag_pipeline(query,qdrant_client):
    embeddings = create_embeddings(model="gemini-embedding-2",content=query)
   
    retrieved_context = retrieve_data(embeddings, qdrant_client,5)
    preprocessed_context = process_context(retrieved_context)
    prompt = build_prompt(preprocessed_context,query)
    answer = generate_answer(prompt)

    final_result = {
        "answer": answer,
        "question": query,
        "retrieved_context_ids": retrieved_context["retrieved_context_ids"],
        "retrieved_context": retrieved_context["retrieved_context"],
        "similarity_scores": retrieved_context["similarity_scores"]
    }

    return final_result




    