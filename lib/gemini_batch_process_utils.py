import os
import time
import json
import logging
import asyncio
from typing import List, Dict, Any, Optional, Callable, Tuple
from datetime import datetime
import google.generativeai as genai
from google.generativeai import types
import copy

# Configure logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

class GeminiBatchProcessor:
    """
    General-purpose Gemini batch processing class using concurrent async calls.
    The system instruction is set once upon initialization for the entire batch.
    """
    
    def __init__(self, 
                 gemini_api_key: Optional[str] = None,
                 model_name: str = "gemini-1.5-flash-latest",
                 system_prompt: Optional[str] = None):
        """
        Initialize the batch processor.
        
        Args:
            gemini_api_key: Your Gemini API key (or reads from env var).
            model_name: The Gemini model to use for all requests in this batch.
            system_prompt: The system-level instruction for the model.
        """
        self.api_key = gemini_api_key or os.environ.get('GEMINI_API_KEY')
        if not self.api_key:
            raise ValueError("Gemini API key not found. Set the GEMINI_API_KEY environment variable.")
        
        genai.configure(api_key=self.api_key)
        
        self.model_name = model_name
        self.system_prompt = system_prompt
        
        # Pass the system instruction during model initialization
        self.model_instance = genai.GenerativeModel(
            model_name=self.model_name,
            system_prompt=self.system_prompt
        )
        
        # Batch state
        self.requests = []
        self.metadata = []
        self.results = []
        
    def add_request(self, 
                    custom_id: str,
                    user_prompt: str,
                    system_prompt: Optional[str] = None,
                    conversation: Optional[List[Dict[str, str]]] = None,
                    model: Optional[str] = None,
                    model_args: Optional[Dict[str, Any]] = None) -> "GeminiBatchProcessor":
        """
        Prepares and adds a request to the current batch.
        System instruction is handled by the processor instance.
        """
        if system_prompt:
            self.system_prompt = system_prompt

        messages = []
        if conversation:
            messages.extend(conversation)
        messages.append({"role": "user", "parts": [user_prompt]})
        
        request_kwargs = {'contents': messages}
        
        model_args = model_args or {}
        generation_config_params = {}
        if 'max_output_tokens' in model_args:
            generation_config_params['max_output_tokens'] = model_args['max_output_tokens']
        if 'temperature' in model_args:
            generation_config_params['temperature'] = model_args['temperature']
        if 'top_p' in model_args:
            generation_config_params['top_p'] = model_args['top_p']

        if generation_config_params:
            request_kwargs['generation_config'] = types.GenerationConfig(**generation_config_params)
            
        self.requests.append(request_kwargs)
        self.metadata.append({
            "custom_id": custom_id,
            "user_prompt": user_prompt,
            "conversation": conversation,
            "model": model,
            "system_prompt": system_prompt,
            "timestamp": datetime.now().isoformat()
        })
        return self

    def gather_failure_results(self):
        failed_results = []
        failed_requests = []
        failed_metadata = []
        custom_id_to_request = {request["custom_id"]: request for request in self.requests}
        processed_results = copy.deepcopy(self.results)
        for result in processed_results:
            if result["success"] is False:
                custom_id = result["custom_id"]
                request = custom_id_to_request[custom_id]
                failed_results.append(result)
                failed_requests.append(request)
                failed_metadata.append(self.metadata[processed_results.index(result)])

        return {"failed_results": failed_results, "failed_metadata": failed_metadata, "failed_requests": failed_requests}
    
    def get_results(self):
        return copy.deepcopy(self.results)
    
    def add_requests_and_metadata(self, requests: List[Dict[str, Any]], metadata: List[Dict[str, Any]]):
        #check if the requests are valid
        for request, meta in zip(requests, metadata):
            if "contents" not in request:
                raise ValueError("contents is required in the request")
            if "generation_config" not in request:
                raise ValueError("generation_config for gemini llm api is required in the request")
            if "custom_id" not in meta:
                raise ValueError("custom_id is required in the metadata")
            if "user_prompt" not in meta:
                raise ValueError("user_prompt is required in the metadata")
            if "conversation" not in meta:
                raise ValueError("conversation is required in the metadata")
            if "model" not in meta:
                raise ValueError("model is required in the metadata")
            if "system_prompt" not in meta:
                raise ValueError("system_prompt is required in the metadata")
            if "timestamp" not in meta:
                meta["timestamp"] = datetime.now().isoformat()

        self.requests.extend(requests)
        self.metadata.extend(metadata)
        print(f"Added {len(requests)} requests to the batch")
        print(f"len(self.requests) = {len(self.requests)}")
        return self
    
    # async def submit_and_process(self) -> List[Dict[str, Any]]:
    async def submit_and_wait(self) -> List[Dict[str, Any]]:
        """
        Submits all requests concurrently and processes the results.
        """
        if not self.requests:
            logger.warning("No requests to submit.")
            return []
        
        logger.info(f"Submitting {len(self.requests)} requests concurrently to model '{self.model_name}'...")
        
        tasks = [
            self.model_instance.generate_content_async(**req_kwargs) for req_kwargs in self.requests
        ]
        
        responses = await asyncio.gather(*tasks, return_exceptions=True)
        # responses = [task.result() for task in tasks]

        logger.info("All concurrent requests completed.")
        processed_results = []
        
        for i, response in enumerate(responses):
            meta = self.metadata[i]
            custom_id = meta["custom_id"]
            
            if isinstance(response, Exception):
                logger.error(f"✗ Request for {custom_id} failed: {response}")
                processed_results.append({
                    "custom_id": custom_id, "response": None, "metadata": meta,
                    "success": False, "error": str(response),
                    "processing_timestamp": datetime.now().isoformat()
                })
            else:
                try:
                    processed_results.append({
                        "custom_id": custom_id, "response": response.text, "metadata": meta,
                        "success": True, "error": None,
                        "processing_timestamp": datetime.now().isoformat()
                    })
                    logger.info(f"✓ Processed {custom_id}")
                except Exception as e:
                    logger.error(f"✗ Error parsing response for {custom_id}: {e}")
                    processed_results.append({
                        "custom_id": custom_id, "response": str(response), "metadata": meta,
                        "success": False, "error": str(e),
                        "processing_timestamp": datetime.now().isoformat()
                    })

        self.results = processed_results
        return processed_results
    
    def clear_batch(self):
        """Clear current batch to prepare for new requests."""
        self.requests, self.metadata, self.results = [], [], []
    
    def save_results(self, filename: str, format: str = "json"):
        """Save results to a file."""
        if not self.results:
            logger.warning("No results to save.")
            return
        try:
            if format.lower() == "json":
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(self.results, f, indent=2, ensure_ascii=False)
            elif format.lower() == "csv":
                import csv
                if not self.results: return
                flat_data = [{
                    "custom_id": res.get("custom_id"), "response": res.get("response"),
                    "success": res.get("success"), "error": res.get("error"),
                    "processing_timestamp": res.get("processing_timestamp"),
                    **res.get("metadata", {})
                } for res in self.results]
                fieldnames = sorted(list(set(key for row in flat_data for key in row.keys())))
                with open(filename, 'w', newline='', encoding='utf-8') as f:
                    writer = csv.DictWriter(f, fieldnames=fieldnames)
                    writer.writeheader()
                    writer.writerows(flat_data)
            logger.info(f"Results saved to {filename}")
        except Exception as e:
            logger.error(f"Error saving results: {e}")

# --- Simplified Example Function ---

async def example_judge_essay_batch_processing():
    """Example of how to run the batch processing asynchronously."""
    
    # The system instruction is defined once for the entire batch.
    essay_judge_instruction = "You are an expert essay judge. You will be given a user prompt asking you to compare two essays. Provide a concise judgment."
    
    # Initialize the processor with the system instruction.
    processor = GeminiBatchProcessor(
        model_name="gemini-1.5-flash-latest",
        system_prompt=essay_judge_instruction
    )
    
    essay_pairs = [(0, 1), (1, 2), (2, 3)]
    
    # Add requests to the batch. Note we no longer pass system prompts here.
    for i, (index1, index2) in enumerate(essay_pairs):
        user_prompt = f"Please judge the comparison between essay {index1} and essay {index2}."
        processor.add_request(
            custom_id=f"judge_comparison_{i}",
            user_prompt=user_prompt,
            system_prompt=essay_judge_instruction,
            model="gemini-1.5-flash-latest",
            model_args={"max_output_tokens": 1024, "temperature": 0.1}
        )
    
    results = await processor.submit_and_process()
    processor.save_results("judge_results.json")
    return results

if __name__ == "__main__":
    import env_utils
    env_utils.set_env_vars(env_utils.load_env_file("../env"))

    # To run this, make sure your GEMINI_API_KEY is set as an environment variable
    if not os.environ.get("GEMINI_API_KEY"):
         print("GEMINI_API_KEY environment variable not set. Please set it to run the example.")
    else:
        # Use asyncio.run() to execute the top-level async function
        example_results = asyncio.run(example_judge_essay_batch_processing())
        print(f"\nProcessed {len(example_results)} batch requests.")
        print(json.dumps(example_results, indent=2, ensure_ascii=False))