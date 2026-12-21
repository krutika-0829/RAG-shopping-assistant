from fastapi import Request
from starlette.middleware.base import BaseHTTPMiddleware
import uuid
import logging 

logger = logging.getLogger(__name__)

# BaseHTTPMiddleware is a base class provided by starlette that allows  us to create custom middleware
# uuid genrates universally unique identifiers 
# dispatch handles incoming requests 
# it is async because handling http requests often ionvolves I/O operations sch as waiting for database queries or API responses 


class RequestIDMiddleware(BaseHTTPMiddleware):
    async def dispatch(self, request: Request, call_next):
        # new ID is genreated for eaach incoming request
        request_id = str(uuid.uuid4())

        #FastAPI/Starlette provides request.state to store custom information associated with an individual request.
        request.state.request_id = request_id

        logger.info(f"Request started: {request.method} {request.url.path}(request_id: {request_id})")
        # call_next(request) passes the request forward so that the next middleware or endpoint can process it.
        response = await call_next(request)

        response.headers["X-Request-ID"] = request_id
        logger.info(f"Request completd: {request.method} {request.url.path} (request_id: {request_id})")

        return response 



