import copy
from typing import Dict, List, Optional, Tuple, Union

from autogen.oai.client import OpenAIWrapper
from autogen.agentchat import Agent, ConversableAgent
from autogen.agentchat.contrib.img_utils import (
    gpt4v_formatter,
    message_formatter_pil_to_b64,
    get_image_data,
)
from autogen.code_utils import content_str

from autogen._pydantic import model_dump

# Monkey patch to fix AutoGen Gemini bug where PIL Images are appended instead of Part objects
# This fixes the bug at line 336 of autogen/oai/gemini.py where it incorrectly appends a PIL Image
try:
    from autogen.oai.gemini import GeminiClient
    from google.ai.generativelanguage import Part, Blob
    
    original_oai_content_to_gemini_content = GeminiClient._oai_content_to_gemini_content
    
    def patched_oai_content_to_gemini_content(self, content):
        """Patched version that correctly converts images to Part objects instead of PIL Images"""
        rst = []
        if isinstance(content, str):
            if content == "":
                content = "empty"  # Empty content is not allowed.
            if self.use_vertexai:
                from vertexai.generative_models import Part as VertexAIPart
                rst.append(VertexAIPart.from_text(content))
            else:
                rst.append(Part(text=content))
            return rst

        assert isinstance(content, list)

        for msg in content:
            if isinstance(msg, dict):
                assert "type" in msg, f"Missing 'type' field in message: {msg}"
                if msg["type"] == "text":
                    if self.use_vertexai:
                        from vertexai.generative_models import Part as VertexAIPart
                        rst.append(VertexAIPart.from_text(text=msg["text"]))
                    else:
                        rst.append(Part(text=msg["text"]))
                elif msg["type"] == "image_url":
                    if self.use_vertexai:
                        from vertexai.generative_models import Part as VertexAIPart
                        img_url = msg["image_url"]["url"]
                        img = get_image_data(img_url, use_b64=False)
                        img_part = VertexAIPart.from_data(img, mime_type="image/png")
                        rst.append(img_part)
                    else:
                        # Fix: Create Part object from image data instead of PIL Image
                        # Original code incorrectly did: rst.append(img) where img is a PIL Image
                        img_url = msg["image_url"]["url"]
                        img_bytes = get_image_data(img_url, use_b64=False)
                        # Create Part with inline_data using Blob
                        img_part = Part(inline_data=Blob(mime_type="image/png", data=img_bytes))
                        rst.append(img_part)
                else:
                    raise ValueError(f"Unsupported message type: {msg['type']}")
            else:
                raise ValueError(f"Unsupported message type: {type(msg)}")
        return rst
    
    # Apply the monkey patch
    GeminiClient._oai_content_to_gemini_content = patched_oai_content_to_gemini_content
except ImportError:
    # If GeminiClient is not available, skip the patch
    pass

DEFAULT_LMM_SYS_MSG = """You are a helpful AI assistant."""
DEFAULT_MODEL = "gpt-4-turbo"


class MultimodalConversableAgent(ConversableAgent):
    DEFAULT_CONFIG = {
        "model": DEFAULT_MODEL,
    }

    def __init__(
        self,
        name: str,
        system_message: Optional[Union[str, List]] = DEFAULT_LMM_SYS_MSG,
        is_termination_msg: str = None,
        *args,
        **kwargs,
    ):
        """
        Args:
            name (str): agent name.
            system_message (str): system message for the OpenAIWrapper inference.
                Please override this attribute if you want to reprogram the agent.
            **kwargs (dict): Please refer to other kwargs in
                [ConversableAgent](../conversable_agent#__init__).
        """
        super().__init__(
            name,
            system_message,
            is_termination_msg=is_termination_msg,
            *args,
            **kwargs,
        )
        # call the setter to handle special format.
        self.update_system_message(system_message)
        self._is_termination_msg = (
            is_termination_msg
            if is_termination_msg is not None
            else (lambda x: content_str(x.get("content")) == "TERMINATE")
        )

        # Override the `generate_oai_reply`
        self.replace_reply_func(ConversableAgent.generate_oai_reply, MultimodalConversableAgent.generate_oai_reply)
        self.replace_reply_func(
            ConversableAgent.a_generate_oai_reply,
            MultimodalConversableAgent.a_generate_oai_reply,
        )

    def update_system_message(self, system_message: Union[Dict, List, str]):
        """Update the system message.

        Args:
            system_message (str): system message for the OpenAIWrapper inference.
        """
        self._oai_system_message[0]["content"] = self._message_to_dict(system_message)["content"]
        self._oai_system_message[0]["role"] = "system"

    @staticmethod
    def _message_to_dict(message: Union[Dict, List, str]) -> Dict:
        """Convert a message to a dictionary. This implementation
        handles the GPT-4V formatting for easier prompts.

        The message can be a string, a dictionary, or a list of dictionaries:
            - If it's a string, it will be cast into a list and placed in the 'content' field.
            - If it's a list, it will be directly placed in the 'content' field.
            - If it's a dictionary, it is already in message dict format. The 'content' field of this dictionary
            will be processed using the gpt4v_formatter.
        """
        if isinstance(message, str):
            return {"content": gpt4v_formatter(message, img_format="pil")}
        if isinstance(message, list):
            return {"content": message}
        if isinstance(message, dict):
            assert "content" in message, "The message dict must have a `content` field"
            if isinstance(message["content"], str):
                message = copy.deepcopy(message)
                message["content"] = gpt4v_formatter(message["content"], img_format="pil")
            try:
                content_str(message["content"])
            except (TypeError, ValueError) as e:
                print("The `content` field should be compatible with the content_str function!")
                raise e
            return message
        raise ValueError(f"Unsupported message type: {type(message)}")

    def generate_oai_reply(
        self,
        messages: Optional[List[Dict]] = None,
        sender: Optional[Agent] = None,
        config: Optional[OpenAIWrapper] = None,
    ) -> Tuple[bool, Union[str, Dict, None]]:
        """Generate a reply using autogen.oai."""
        client = self.client if config is None else config
        if client is None:
            return False, None
        if messages is None:
            messages = self._oai_messages[sender]

        messages_with_b64_img = message_formatter_pil_to_b64(self._oai_system_message + messages)

        # TODO: #1143 handle token limit exceeded error
        response = client.create(context=messages[-1].pop("context", None), messages=messages_with_b64_img)

        # TODO: line 301, line 271 is converting messages to dict. Can be removed after ChatCompletionMessage_to_dict is merged.
        extracted_responses = client.extract_text_or_completion_object(response)
        
        # Check if extraction returned any results
        if not extracted_responses or len(extracted_responses) == 0:
            # Log the raw response for debugging
            response_str = str(response)
            response_type = type(response).__name__
            error_msg = (
                f"Failed to extract response from LLM. "
                f"extract_text_or_completion_object returned an empty list. "
                f"Response type: {response_type}, "
                f"Response (first 500 chars): {response_str[:500]}"
            )
            print(f"ERROR: {error_msg}")
            # Try to get more details about the response structure for debugging
            if hasattr(response, '__dict__'):
                print(f"Response attributes: {list(response.__dict__.keys())}")
            if hasattr(response, 'choices'):
                print(f"Response has choices attribute: True")
                if len(response.choices) > 0:
                    print(f"First choice type: {type(response.choices[0])}")
                    print(f"First choice attributes: {list(response.choices[0].__dict__.keys()) if hasattr(response.choices[0], '__dict__') else 'N/A'}")
            raise ValueError(error_msg)
        
        extracted_response = extracted_responses[0]
        if not isinstance(extracted_response, str):
            extracted_response = model_dump(extracted_response)
        return True, extracted_response
