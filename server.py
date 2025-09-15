#!/usr/bin/env python3
"""Web server template for Caminu-generated agents"""

import asyncio
import os
import logging
from typing import Any, Dict
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, FileResponse
from pydantic import BaseModel
import uvicorn
from agent import main_agent
from agents import Runner, Session
import os
import threading
import psutil
import gc
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global session for simple chat continuity
# For production, you'd want per-user session management
try:
    chat_session = Session()
except Exception as e:
    logger.warning("Could not create session: " + str(e))
    chat_session = None

# Thread pool for controlled concurrency
max_workers = min(4, os.cpu_count() or 1)
thread_pool = ThreadPoolExecutor(max_workers=max_workers)
logger.info("Initialized thread pool with " + str(max_workers) + " workers")

app = FastAPI(
    title="{agent_name}",
    description="{agent_description}",
    version="1.0.0"
)

class AgentRequest(BaseModel):
    prompt: str = "{default_prompt}"

class AgentResponse(BaseModel):
    response: str
    status: str = "success"

@app.get("/", response_class=HTMLResponse)
async def ui():
    """Serve the UI interface"""
    try:
        # Try to serve the index.html file
        html_path = Path(__file__).parent / "index.html"
        if html_path.exists():
            return HTMLResponse(content=html_path.read_text(), status_code=200)
        else:
            # Fallback: Basic API info if no UI file found
            return HTMLResponse(content=f"""
            <!DOCTYPE html>
            <html>
            <head><title>{agent_name}</title></head>
            <body>
                <h1>{agent_name}</h1>
                <p>{agent_description}</p>
                <p>API Endpoints:</p>
                <ul>
                    <li>POST /generate - Generate a response from a prompt</li>
                    <li>GET /health - Health check</li>
                </ul>
            </body>
            </html>
            """, status_code=200)
    except Exception as e:
        logger.error("Error serving UI: " + str(e))
        return HTMLResponse(content="<h1>UI Error</h1><p>Could not load interface</p>", status_code=500)

@app.get("/api")
async def api_info():
    """API information endpoint"""
    return {
        "message": "Welcome to {agent_name}",
        "endpoints": {
            "GET /": "User interface",
            "POST /generate": "Generate a response from a prompt",
            "POST /chat": "Chat endpoint for conversational agents",
            "GET /health": "Health check",
            "GET /api": "This API information"
        }
    }

@app.get("/health")
async def health():
    try:
        memory_info = psutil.virtual_memory()
        thread_count = threading.active_count()
        
        # Determine health status
        status = "healthy"
        if memory_info.percent > 85:
            status = "warning_high_memory"
        if thread_count > 50:
            status = "warning_high_threads" 
        if memory_info.percent > 95 or thread_count > 100:
            status = "unhealthy"
            
        return {
            "status": status,
            "service": "{agent_slug}",
            "resources": {
                "memory_percent": memory_info.percent,
                "memory_available_mb": memory_info.available // 1024 // 1024,
                "thread_count": thread_count,
                "cpu_count": os.cpu_count()
            }
        }
    except Exception as e:
        logger.error("Health check error: " + str(e))
        return {"status": "error", "service": "{agent_slug}", "error": str(e)}

@app.post("/generate", response_model=AgentResponse)
async def generate(request: AgentRequest):
    try:
        logger.info("Processing request: " + str(request.prompt[:100]) + "...")
        
        # Force garbage collection to free memory
        gc.collect()
        
        # Run the agent
        result = await Runner().run(main_agent, request.prompt)
        return AgentResponse(
            response=result.final_output,
            status="success"
        )
    except Exception as e:
        logger.error("Error generating response: " + str(e))
        # Log system resource info for debugging  
        try:
            memory_info = psutil.virtual_memory()
            thread_count = threading.active_count()
            logger.error("System state - Memory: " + str(memory_info.percent) + "% used, Threads: " + str(thread_count))
        except:
            pass
        raise HTTPException(status_code=500, detail="Error generating response: " + str(e))

@app.post("/chat", response_model=AgentResponse)
async def chat(request: AgentRequest):
    """Chat endpoint for conversational agents"""
    try:
        logger.info("Processing chat request: " + str(request.prompt[:100]) + "...")
        
        # Force garbage collection to free memory
        gc.collect()
        
        # Try with session first (for conversational agents)
        try:
            if chat_session:
                result = await Runner().run(main_agent, request.prompt, session=chat_session)
            else:
                result = await Runner().run(main_agent, request.prompt)
        except Exception as session_error:
            logger.warning("Session-based run failed: " + str(session_error) + ", trying without session")
            # Fallback to no session (for simple agents)
            result = await Runner().run(main_agent, request.prompt)
            
        return AgentResponse(
            response=result.final_output,
            status="success"
        )
    except Exception as e:
        logger.error("Error in chat: " + str(e))
        # Log system resource info for debugging
        try:
            memory_info = psutil.virtual_memory()
            thread_count = threading.active_count()
            logger.error("System state - Memory: " + str(memory_info.percent) + "% used, Threads: " + str(thread_count))
        except:
            pass
        raise HTTPException(status_code=500, detail="Error in chat: " + str(e))

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 8080))
    workers = min(2, os.cpu_count() or 1)  # Limit workers to reduce thread usage
    logger.info("Starting server on port " + str(port) + " with " + str(workers) + " workers")
    
    # Log startup system info
    try:
        memory_info = psutil.virtual_memory() 
        logger.info("System startup - Memory: " + str(memory_info.total // 1024 // 1024) + "MB total, " + str(memory_info.available // 1024 // 1024) + "MB available")
        logger.info("CPUs available: " + str(os.cpu_count()))
    except Exception as e:
        logger.warning("Could not get system info: " + str(e))
    
    uvicorn.run(
        "server:app",
        host="0.0.0.0",
        port=port,
        workers=1,  # Use single worker to reduce memory/thread usage
        log_level="info",
        access_log=False,  # Reduce logging overhead
        limit_concurrency=16,  # Limit concurrent connections
        limit_max_requests=1000,  # Restart worker after 1000 requests to free memory
    )