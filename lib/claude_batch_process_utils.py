import os
import time
import json
import logging
from typing import List, Dict, Any, Optional, Callable, Tuple, Union
from datetime import datetime
import anthropic
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ClaudeBatchProcessor:
    """
    General-purpose Claude batch processing class that can handle various types of batch operations.
    
    Features:
    - Automatic batch request preparation
    - Flexible request building with custom prompts
    - Batch submission and monitoring
    - Result processing and error handling
    - Integration with existing function patterns
    - Support for different Claude models
    """
    
    def __init__(self, 
                 anthropic_api_key: Optional[str] = None,
                 default_model: str = "claude-sonnet-4-20250514",
                 max_batch_size: int = 100,
                 default_system_prompt: str = ""):
        """
        Initialize the batch processor.
        
        Args:
            anthropic_api_key: Anthropic API key (defaults to env var)
            default_model: Default Claude model to use
            max_batch_size: Maximum requests per batch
            default_system_prompt: Default system prompt for all requests
        """
        self.api_key = anthropic_api_key or os.environ.get('ANTHROPIC_API_KEY')
        if not self.api_key:
            raise ValueError("Anthropic API key not found. Set ANTHROPIC_API_KEY environment variable.")
        
        self.client = anthropic.Anthropic(api_key=self.api_key)
        self.default_model = default_model
        self.max_batch_size = max_batch_size
        self.default_system_prompt = default_system_prompt
        
        # Batch state
        self.requests = []
        self.metadata = []
        self.results = []
        
    # def add_request(self, 
    #                custom_id: str,
    #                user_prompt: str,
    #                system_prompt: Optional[str] = None,
    #                conversation: Optional[List[Dict[str, str]]] = None,
    #                model: Optional[str] = None,
    #                model_args: Optional[Dict[str, Any]] = None,
    #                ) -> "ClaudeBatchProcessor":
    #     """
    #     Add a request to the current batch.
        
    #     Args:
    #         custom_id: Unique identifier for this request
    #         user_prompt: User prompt text
    #         system_prompt: System prompt (defaults to class default)
    #         conversation: Previous conversation history
    #         model: Claude model to use (defaults to class default)
    #         model_args: Additional LLM parameters (max_tokens, temperature, etc.)
            
    #     Returns:
    #         Self for method chaining
    #     """
    #     # Build messages
    #     messages = []
    #     if conversation and conversation != []:
    #         # Filter out system messages since we handle them separately
    #         messages.extend([msg for msg in conversation if msg.get('role') != 'system'])
        
    #     # Add the user prompt
    #     messages.append({"role": "user", "content": user_prompt})
        
    #     # Set up parameters
    #     params = {
    #         "model": model or self.default_model,
    #         "messages": messages,
    #         "max_tokens": min(model_args.get('max_tokens', 4000), 32000),
    #         "temperature": model_args.get('temperature', 0.1),
    #         "top_p": model_args.get('top_p', 0.9),
    #     }
        
    #     # Add system prompt if provided
    #     final_system_prompt = system_prompt or self.default_system_prompt
    #     if final_system_prompt:
    #         params["system"] = final_system_prompt
        
    #     # Add any additional parameters
    #     for key, value in model_args.items():
    #         if key not in ['max_tokens', 'temperature', 'top_p']:
    #             if key == 'max_tokens':
    #                 params[key] = min(value, 32000)
    #             else:
    #                 params[key] = value
        
    #     # Create batch request
    #     batch_request = {
    #         "custom_id": custom_id,
    #         "params": params
    #     }
        
    #     # Store request and metadata
    #     self.requests.append(batch_request)
    #     self.metadata.append({
    #         "custom_id": copy.deepcopy(custom_id),
    #         "user_prompt": copy.deepcopy(user_prompt),
    #         "system_prompt": copy.deepcopy(final_system_prompt) if final_system_prompt else "",
    #         "conversation": copy.deepcopy(conversation) if conversation else [],
    #         "model": copy.deepcopy(params["model"]),
    #         "timestamp": datetime.now().isoformat()
    #     })
        
    #     return self

    
    def _extract_tool_uses(self, message_obj):
        """
        Given an Anthropic Messages response object (after .parse()),
        return a list of tool_use blocks: [{'id':..., 'name':..., 'input':...}, ...]
        """
        uses = []
        for blk in getattr(message_obj, "content", []) or []:
            # Python SDK: blk.type in {"tool_use","text","input_json","output_json",...}
            if getattr(blk, "type", None) == "tool_use":
                uses.append({
                    "id": blk.id,
                    "name": blk.name,
                    "input": getattr(blk, "input", {}) or {}
                })
        return uses

    def _build_tool_result_blocks(self, tool_uses: List[Dict[str, Any]], tool_executor: Callable):
        """
        Call your Python tools and build 'tool_result' blocks in correct format.
        Each block must include the same tool_use.id and optional result content.
        """
        print(f"DEBUG: Processing {len(tool_uses)} tool uses")
        results = []
        for tu in tool_uses:
            print(f"DEBUG: Tool use {tu}")
            print(f"DEBUG: Type of tu: {type(tu)}")
            assert "name" in tu, f"name is required in the tool_use: {tu}"
            assert "id" in tu, f"id is required in the tool_use: {tu}"
            assert "input" in tu, f"input is required in the tool_use: {tu}"

            try:
                out = tool_executor(tu["name"], tu["input"])
                # Convert to string in a more readable way
                if isinstance(out, dict):
                    content = json.dumps(out, ensure_ascii=False, indent=2)
                else:
                    content = str(out)
                    
                results.append({
                    "type": "tool_result",
                    "tool_use_id": tu["id"],
                    "content": content
                })
            except Exception as e:
                results.append({
                    "type": "tool_result",
                    "tool_use_id": tu["id"],
                    "content": f"ERROR: {e}"
                })
        return results

    def add_request(self, 
            custom_id: str,
            user_prompt: str,
            system_prompt: Optional[str] = None,
            conversation: Optional[List[Dict[str, str]]] = None,
            model: Optional[str] = None,
            model_args: Optional[Dict[str, Any]] = None,
            tools: Optional[List[Dict[str, Any]]] = None,
            tool_choice: Optional[Dict[str, str]] = None,
            ) -> "ClaudeBatchProcessor":

        if model_args is None:
            model_args = {}

        # Build messages (exclude system; Anthropic uses top-level "system")
        messages = []
        if conversation:
            messages.extend([m for m in conversation if m.get("role") != "system"])
        messages.append({"role": "user", "content": user_prompt})

        default_params = {
            "model": model or self.default_model,
            "messages": messages,
            "max_tokens": 32000,
            "temperature": 0.1,
            "top_p": 0.9,
        }

        params = default_params.copy()
        params.update(model_args)

        final_system_prompt = system_prompt or self.default_system_prompt
        if final_system_prompt:
            params["system"] = final_system_prompt

        # Add tools / tool_choice if provided
        if tools:
            params["tools"] = tools
        # when using extended thinking and tool use, the following tool_choice will cause an error: {"type": "any"} and {"type": "tool", "name": "..."}. 
        # Only {"type": "auto"} (default value) and {"type": "none"} are compatible with extended thinking.
        if tool_choice is not None:
            params["tool_choice"] = tool_choice  # e.g., {"type":"auto"}, {"type":"none"}, or {"type":"tool","name":"my_tool"}, or {"type":"any"}

        # # Extra params passthrough
        # for k, v in model_args.items():
        #     if k not in {'max_tokens', 'temperature', 'top_p'}:
        #         params[k] = v

        self.requests.append({"custom_id": custom_id, "params": params})
        self.metadata.append({
            "custom_id": custom_id,
            "user_prompt": user_prompt,
            "system_prompt": final_system_prompt or "",
            "conversation": conversation or [],
            "model": params["model"],
            "timestamp": datetime.now().isoformat()
        })
        return self

    
    def gather_failure_results(self):
        # self.clear_batch()
        # failed_metadata = []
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
        # check if the requests are valid
        for request, meta in zip(requests, metadata):
            if "custom_id" not in request:
                raise ValueError("custom_id is required in the request")
            if "params" not in request:
                raise ValueError("params for claude llm api is required in the request")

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
        print(f"Added {len(requests)} requests to the batch")
        print(f"len(self.requests) = {len(self.requests)}")
        return self
    
    # def add_function_based_request(self,
    #                              custom_id: str,
    #                              system_prompt_getter: Callable[[], str],
    #                              user_prompt_getter: Callable[[], str],
    #                              model: Optional[str] = None,
    #                              model_args: Optional[Dict[str, Any]] = None,
    #                              ) -> "ClaudeBatchProcessor":
    #     """
    #     Add a request using function-based prompt generation (compatible with your existing pattern).
        
    #     Args:
    #         custom_id: Unique identifier for this request
    #         system_prompt_getter: Function that returns system prompt
    #         user_prompt_getter: Function that returns user prompt
    #         model: Claude model to use
    #         model_args: Additional LLM parameters
            
    #     Returns:
    #         Self for method chaining
    #     """
    #     system_prompt = system_prompt_getter()
    #     user_prompt = user_prompt_getter()
        
    #     return self.add_request(
    #         custom_id=custom_id,
    #         user_prompt=user_prompt,
    #         system_prompt=system_prompt,
    #         model=model,
    #         model_args=model_args,
    #     )
    
    def submit_batch(self) -> Optional[str]:
        """
        Submit the current batch to Claude API.
        
        Returns:
            Batch ID if successful, None if failed
        """
        print(f"DEBUG: Submitting {len(self.requests)} requests")
        for req in self.requests:
            print(f"DEBUG: Request tools: {req['params'].get('tools', 'None')}")

        if not self.requests:
            logger.warning("No requests to submit")
            return None
        
        try:
            logger.info(f"Submitting batch with {len(self.requests)} requests...")
            
            message_batch = self.client.messages.batches.create(requests=self.requests)
            batch_id = message_batch.id
            logger.info(f"Batch submitted successfully. Batch ID: {batch_id}")
            
            return batch_id
            
        except Exception as e:
            logger.error(f"Error submitting batch: {e}")
            return None
    
    def wait_for_completion(self, batch_id: str, check_interval: int = 30) -> bool:
        """
        Wait for batch completion.
        
        Args:
            batch_id: Batch ID to monitor
            check_interval: Seconds between status checks
            
        Returns:
            True if completed successfully, False otherwise
        """
        logger.info("Waiting for batch completion...")
        
        while True:
            try:
                batch_status = self.client.messages.batches.retrieve(batch_id)
                logger.info(f"Status: {batch_status.processing_status}")
                
                if batch_status.processing_status == "ended":
                    logger.info("Batch completed successfully!")
                    return True
                elif batch_status.processing_status in ["canceling", "canceled", "errored", "expired"]:
                    logger.error(f"Batch failed with status: {batch_status.processing_status}")
                    return False
                
                time.sleep(check_interval)
                
            except Exception as e:
                logger.error(f"Error checking batch status: {e}")
                return False
    
    # def process_results(self, batch_id: str) -> List[Dict[str, Any]]:
    #     """
    #     Process and retrieve batch results.
        
    #     Args:
    #         batch_id: Batch ID to process
            
    #     Returns:
    #         List of processed results with metadata
    #     """
    #     try:
    #         logger.info("Retrieving batch results...")
    #         batch_results = self.client.messages.batches.results(batch_id)
            
    #         processed_results = []
    #         metadata_map = {meta["custom_id"]: meta for meta in self.metadata}
            
    #         for result in batch_results:
    #             if hasattr(result, 'result') and result.result:
    #                 custom_id = result.custom_id
    #                 meta = metadata_map.get(custom_id)
                    
    #                 if meta:
    #                     try:
    #                         response_text = result.result.message.content[0].text
    #                         response = str(result)
                            
    #                         processed_result = {
    #                             "custom_id": custom_id,
    #                             "result": response,
    #                             "response": response_text,
    #                             "metadata": meta,
    #                             "success": True,
    #                             "processing_timestamp": datetime.now().isoformat()
    #                         }
                            
    #                         processed_results.append(processed_result)
    #                         logger.info(f"✓ Processed {custom_id}")
                            
    #                     except Exception as e:
    #                         logger.error(f"✗ Error processing {custom_id}: {e}")
    #                         processed_results.append({
    #                             "custom_id": custom_id,
    #                             "result": str(result),
    #                             "response": None,
    #                             "metadata": meta,
    #                             "success": False,
    #                             "error": str(e),
    #                             "processing_timestamp": datetime.now().isoformat()
    #                         })
            
    #         self.results = processed_results
    #         return processed_results
            
    #     except Exception as e:
    #         logger.error(f"Error processing batch results: {e}")
    #         return []
    
    def process_results(self, batch_id: str) -> List[Dict[str, Any]]:
        try:
            logger.info("Retrieving batch results...")
            batch_results = self.client.messages.batches.results(batch_id)

            processed_results = []
            metadata_map = {meta["custom_id"]: meta for meta in self.metadata}

            for item in batch_results:
                custom_id = getattr(item, "custom_id", None)
                meta = metadata_map.get(custom_id, {})
                
                # Check the result type
                result_type = getattr(item.result, 'type', None)
                print(f"DEBUG: Processing {custom_id}, result type: {result_type}")
                
                if result_type == 'succeeded':
                    # Successful result - extract from item.result.message
                    try:
                        message = item.result.message

                        # TODO: do we need to somehow maintain the block structure and blocks' order?
                        response_text = ""
                        tool_uses = []
                        
                        # Extract content blocks
                        for block in getattr(message, 'content', []):
                            block_type = getattr(block, 'type', None)
                            print(f"DEBUG: Block type: {block_type}")
                            
                            if block_type == 'text':
                                response_text += getattr(block, 'text', '')
                            elif block_type == 'tool_use':
                                tool_use_dict = {
                                    "id": getattr(block, 'id', ''),
                                    "name": getattr(block, 'name', ''),
                                    "input": getattr(block, 'input', {}) or {}
                                }
                                tool_uses.append(tool_use_dict)
                                print(f"DEBUG: Found tool use: {tool_use_dict}")
                            else:
                                raise NotImplementedError(f"Unknown block type: {block}")

                        processed_results.append({
                            "custom_id": custom_id,
                            "success": True,  # This is a successful result!
                            "response_text": response_text,
                            "tool_uses": tool_uses,
                            "raw": str(item),
                            "metadata": meta,
                            "processing_timestamp": datetime.now().isoformat()
                        })

                    except Exception as e:
                        print(f"DEBUG: Error processing successful result: {e}")
                        processed_results.append({
                            "custom_id": custom_id,
                            "success": False,
                            "response_text": "",
                            "tool_uses": [],
                            "error": f"Parse error: {str(e)}",
                            "raw": str(item),
                            "metadata": meta,
                            "processing_timestamp": datetime.now().isoformat()
                        })
                    
                elif result_type == 'errored':
                    # Failed result
                    error_info = getattr(item.result, 'error', 'Unknown error')
                    processed_results.append({
                        "custom_id": custom_id,
                        "success": False,
                        "response_text": "",
                        "tool_uses": [],
                        "error": str(error_info),
                        "raw": str(item),
                        "metadata": meta,
                        "processing_timestamp": datetime.now().isoformat()
                    })
                    
                else:
                    # Unknown result type
                    print(f"DEBUG: Unknown result type: {result_type}")
                    processed_results.append({
                        "custom_id": custom_id,
                        "success": False,
                        "response_text": "",
                        "tool_uses": [],
                        "error": f"Unknown result type: {result_type}",
                        "raw": str(item),
                        "metadata": meta,
                        "processing_timestamp": datetime.now().isoformat()
                    })

            self.results = processed_results
            return processed_results

        except Exception as e:
            logger.error(f"Error processing batch results: {e}")
            import traceback
            traceback.print_exc()
            return []

    def submit_and_wait(self, check_interval: int = 30) -> List[Dict[str, Any]]:
        """
        Submit batch and wait for completion, then process results.
        
        Args:
            check_interval: Seconds between status checks
            
        Returns:
            List of processed results
        """
        batch_id = self.submit_batch()
        if not batch_id:
            return []
        
        if not self.wait_for_completion(batch_id, check_interval):
            return []
        
        return self.process_results(batch_id)
    
    def clear_batch(self):
        """Clear current batch to prepare for new requests."""
        self.requests = []
        self.metadata = []
        self.results = []
    
    def get_status(self) -> Dict[str, Any]:
        """
        Get the current status of batch processing.
        
        Returns:
            Status dictionary with provider-specific information
        """
        return {
            "processor_type": "ClaudeBatchProcessor",
            "default_model": self.default_model,
            "max_batch_size": self.max_batch_size,
            "current_batch_size": len(self.requests),
            "requests_queued": len(self.requests),
            "metadata_count": len(self.metadata),
            "results_count": len(self.results),
            "api_key_configured": bool(self.api_key),
            "timestamp": datetime.now().isoformat()
        }

    def save_results(self, filename: str, format: str = "json"):
        """
        Save results to file.
        
        Args:
            filename: Output filename
            format: 'json' or 'csv'
        """
        if not self.results:
            logger.warning("No results to save")
            return
        
        try:
            if format.lower() == "json":
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(self.results, f, indent=2, ensure_ascii=False)
            elif format.lower() == "csv":
                import csv
                
                # Flatten results for CSV
                csv_data = []
                for result in self.results:
                    flat_result = {
                        "custom_id": result["custom_id"],
                        "response": result["response"],
                        "success": result["success"],
                        "processing_timestamp": result["processing_timestamp"],
                        **result["metadata"]
                    }
                    if "error" in result:
                        flat_result["error"] = result["error"]
                    csv_data.append(flat_result)
                
                if csv_data:
                    fieldnames = set()
                    for row in csv_data:
                        fieldnames.update(row.keys())
                    fieldnames = sorted(list(fieldnames))
                    
                    with open(filename, 'w', newline='', encoding='utf-8') as f:
                        writer = csv.DictWriter(f, fieldnames=fieldnames)
                        writer.writeheader()
                        writer.writerows(csv_data)
            
            logger.info(f"Results saved to {filename}")
            
        except Exception as e:
            logger.error(f"Error saving results: {e}")

    # TODO: the result message should be a list of messages, and append message where they have the same original custom_id
    def run_with_tools(self, tool_executor: Callable, max_rounds: int = 2, check_interval: int = 30) -> List[Dict[str, Any]]:
        """
        Iteratively execute batches and satisfy tool_use calls by posting tool_result
        blocks in follow-up batch requests. Stops when no tool_use remains or max_rounds hit.
        """
        all_round_results = []
        self.all_requests = list(self.requests)  # start with what's queued
        self.all_metadata = list(self.metadata)

        for round_idx in range(max_rounds):
            pending_requests, pending_metadata = [], []

            batch_id = self.submit_batch()
            if not batch_id: break
            if not self.wait_for_completion(batch_id, check_interval): break

            round_results = self.process_results(batch_id)
            # all_round_results.extend(round_results)

            # Build follow-up requests for any that emitted tool_use
            custom_id_to_request = {req["custom_id"]: req for req in self.requests}
            for r in round_results:
                if not r.get("success"): 
                    all_round_results.append(r)
                    continue
                tool_uses = r.get("tool_uses") or []
                if not tool_uses:
                    all_round_results.append(r)
                    continue

                result_with_tool_results = r.copy()
                # Execute tools now
                tool_result_blocks = self._build_tool_result_blocks(tool_uses, tool_executor)

                # Rehydrate prior params & messages and append the tool results
                orig = custom_id_to_request.get(r["custom_id"])
                if not orig:
                    continue
                params = orig["params"]
                new_messages = list(params["messages"])

                # Per Anthropic rules: tool_result blocks MUST be first in the user's content array
                # We create a new user turn composed only of tool_results (you can append extra text if desired).
                # Tools respond back to the model in a following user turn
                user_followup = {
                    "role": "user",
                    "content": tool_result_blocks  # FIRST; text (if any) must come AFTER these
                }

                # Original messages + Tool responses
                new_messages = new_messages + [
                    # assistant’s last message is implied by server; for batch follow-up we just send new user content
                    user_followup
                ]

                result_with_tool_results["messages"] = new_messages

                default_followup_params = {
                    "model": params["model"],
                    "messages": new_messages,
                    "max_tokens": params.get("max_tokens", 4000),
                    "temperature": params.get("temperature", 0.1),
                    "top_p": params.get("top_p", 0.9),
                }

                followup_params = default_followup_params.copy()
                followup_params.update(params)
                
                # carry system, tools, tool_choice if present
                if "system" in params: followup_params["system"] = params["system"]
                if "tools" in params: followup_params["tools"] = params["tools"]
                if "tool_choice" in params: followup_params["tool_choice"] = params["tool_choice"]

                pending_requests.append({
                    "custom_id": f"{r['custom_id']}__round{round_idx+1}",
                    "params": followup_params
                })
                pending_metadata.append({
                    **self.metadata[self.requests.index(orig)],  # carry existing meta
                    "round": round_idx + 1,
                    "timestamp": datetime.now().isoformat()
                })

                all_round_results.append(result_with_tool_results)

            # Submit current pending requests
            self.requests = pending_requests
            self.metadata = pending_metadata

            # If no follow-ups were created, we're done
            if not pending_requests:
                break    

        # preserve last round’s results in self.results
        return all_round_results


# Compatibility functions for your existing pattern
def create_batch_processor(**kwargs) -> ClaudeBatchProcessor:
    """Create a new batch processor instance."""
    return ClaudeBatchProcessor(**kwargs)


def process_batch_with_functions(tasks: List[Tuple[str, Callable, Callable]], 
                               model: str = "claude-sonnet-4-20250514",
                               model_args: Optional[Dict[str, Any]] = None,
                               ) -> List[Dict[str, Any]]:
    """
    Process a batch using function-based prompt generation (matches your executor pattern).
    
    Args:
        tasks: List of (custom_id, system_prompt_getter, user_prompt_getter) tuples
        model: Claude model to use
        model_args: Additional LLM parameters
        
    Returns:
        List of processed results
    """
    processor = ClaudeBatchProcessor(default_model=model)
    
    # Add all requests
    for custom_id, system_prompt_getter, user_prompt_getter in tasks:
        processor.add_function_based_request(
            custom_id=custom_id,
            system_prompt_getter=system_prompt_getter,
            user_prompt_getter=user_prompt_getter,
            model_args=model_args,
        )
    
    # Process batch
    return processor.submit_and_wait()


# Example usage functions
def example_judge_essay_batch_processing():
    """Example of how to convert your executor pattern to batch processing."""
    
    # Your existing pattern:
    # future = executor.submit(judge_essay_label_classification, (index1, index2), system_prompt, user_prompt, result_key)
    
    # Convert to batch processing:
    processor = ClaudeBatchProcessor()
    
    # Add multiple requests
    for i, (index1, index2) in enumerate([(0, 1), (1, 2), (2, 3)]):
        def get_system_prompt():
            return "You are an expert essay judge..."
        
        def get_user_prompt():
            return f"Please judge the comparison between essay {index1} and essay {index2}..."
        
        processor.add_function_based_request(
            custom_id=f"judge_comparison_{i}",
            system_prompt_getter=get_system_prompt,
            user_prompt_getter=get_user_prompt,
            max_tokens=2000,
            temperature=0.1
        )
    
    # Process all at once
    results = processor.submit_and_wait()
    
    # Save results
    processor.save_results("judge_results.json")

    # # you may want to clear it after processing
    # processor.clear_batch()
    
    return results

# def core_step_for_batch_process(processor, input_requests, output_results):
#     pass

def example_alternative_pattern():
    """Alternative pattern that's even closer to your existing code."""
    
    tasks = []
    
    # Build your tasks list
    for i, (index1, index2) in enumerate([(0, 1), (1, 2), (2, 3)]):
        result_key = f"comparison_{i}"
        
        def get_system_prompt():
            return "You are an expert essay judge..."
        
        def get_user_prompt():
            return f"Please judge essays {index1} vs {index2}..."
        
        tasks.append((result_key, get_system_prompt, get_user_prompt))
    
    # Process all tasks in one batch
    results = process_batch_with_functions(
        tasks=tasks,
        model="claude-sonnet-4-20250514",
        max_tokens=2000,
        temperature=0.1
    )
    
    return results


# Integration with your existing individual function calls
def batch_call_claude_models(requests: List[Dict[str, Any]], 
                           model_function: str = "sonnet4") -> List[str]:
    """
    Batch version of your individual Claude model calls.
    
    Args:
        requests: List of dicts with 'system_prompt', 'conversation', 'LLM_parameters'
        model_function: Which model function to emulate ('sonnet4', 'opus4', etc.)
        
    Returns:
        List of response strings in same order as requests
    """
    model_map = {
        "sonnet4": "claude-sonnet-4-20250514",
        "opus4": "claude-opus-4-20250514",  # Update when available
        "haiku": "claude-3-5-haiku-20241022"
    }
    
    model = model_map.get(model_function, "claude-sonnet-4-20250514")
    processor = ClaudeBatchProcessor(default_model=model)
    
    # Add all requests
    for i, req in enumerate(requests):
        system_prompt = req.get('system_prompt', '')
        conversation = req.get('conversation', [])
        llm_params = req.get('LLM_parameters', {})
        
        # Extract user prompt from conversation
        user_prompt = ""
        if conversation:
            last_msg = conversation[-1]
            if last_msg.get('role') == 'user':
                user_prompt = last_msg.get('content', '')
                conversation = conversation[:-1]  # Remove last message since we'll add it
        
        processor.add_request(
            custom_id=f"request_{i}",
            user_prompt=user_prompt,
            system_prompt=system_prompt,
            conversation=conversation,
            **llm_params
        )
    
    # Process batch
    results = processor.submit_and_wait()
    
    # Return just the response strings in order
    response_map = {r["custom_id"]: r["response"] for r in results if r["success"]}
    return [response_map.get(f"request_{i}", "") for i in range(len(requests))]

def example_run_with_tools():
    # 1) Define tools (JSON schema-like)
    tools = [
        {
            "name": "get_weather",
            "description": "Get weather for a city",
            "input_schema": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"]
            }
        }
    ]

    # 2) Your Python executor that actually performs the tool work
    def tool_executor(name, input_dict):
        print(f"DEBUG: Executing tool {name} with input {input_dict}")
        def get_weather(city):
            return {"city": city, "temp_c": 28, "desc": "Sunny"}

        tool_map = {
            "get_weather": get_weather,
        }

        if name not in tool_map:
            return {"error": f"Unknown tool {name}"}

        rst = tool_map[name](**input_dict)
        return rst

    # 3) Build batch with tool support
    bp = ClaudeBatchProcessor(default_model="claude-3-5-haiku-20241022")  # model name as needed
    bp.add_request(
        custom_id="ex1",
        user_prompt="What's the weather in Taipei? Use the tools if needed.",
        tools=tools,
        tool_choice={"type":"auto"}, 
        model_args={"max_tokens": 800}
    )

    # 4) Run iterative tool loop
    results = bp.run_with_tools(tool_executor, max_rounds=2, check_interval=10)
    print(f"results: {results}")

if __name__ == "__main__":
    # Example usage
    # example_results = example_judge_essay_batch_processing()
    # print(f"Processed {len(example_results)} batch requests")

    print("example_run_with_tools")
    example_run_with_tools()