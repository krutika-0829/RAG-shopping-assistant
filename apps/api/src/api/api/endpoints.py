from fastapi import  Request , APIRouter
from api.api.models import RAGRequest ,RAGResponse
from  api.agents.retrieval_generation import rag_pipeline

from api.core.config import config 
import logging 
from qdrant_client import QdrantClient

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s- %(message)s"

)

logger = logging.getLogger(__name__)

qdrant_client = QdrantClient(url='http://qdrant:6333')

rag_router = APIRouter()   #API router is used when we define enpoints in multiple  files

#  here we are defining a rag function with two parameteres (request: Request),
#  Request is provided by Fastapi/Starlette,
#  it contains info about incoming http request.
#  payload: RAGRequest contains data sent by client in the request body
#  -> RAGResponse indicates that the function is expected to return an object of type RAGResponse.
@rag_router.post("/")
def rag(request: Request,payload: RAGRequest)-> RAGResponse:
    answer = rag_pipeline(payload.query,qdrant_client)

    return RAGResponse(
        request_id=request.state.request_id,
        answer=answer['answer'],

    )


api_router = APIRouter()

api_router.include_router(rag_router,prefix ="/rag",tags=["rag"])