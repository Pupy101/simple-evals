import time
from typing import Any

import openai
from openai import OpenAI

from ..types import MessageList, SamplerBase, SamplerResponse


try:
    import httpx
    from giga import GigaChat
except Exception as e:  # pragma: no cover
    raise ImportError(
        "GigaChat package is not installed. Please install 'giga' package: \n"
        "```\npip install git+https://git@gitlab.com/ru.ush/lightweight-gigachat.git@module\n```"
    ) from e


class GigaCompletionSampler(SamplerBase):
    """
    Sample from OpenAI's chat completion API
    """

    def __init__(
        self,
        model: str = "gpt-3.5-turbo",
        system_message: str | None = None,
        temperature: float = 0.5,
        max_tokens: int = 1024,
    ):
        self._client = GigaChat()
        # using api_key=os.environ.get("OPENAI_API_KEY")  # please set your API_KEY
        self.model = model
        self.system_message = system_message
        self.temperature = temperature
        self.max_tokens = max_tokens

    def _handle_image(
        self, image: str, encoding: str = "base64", format: str = "png", fovea: int = 768
    ):
        new_image = {
            "type": "image_url",
            "image_url": {
                "url": f"data:image/{format};{encoding},{image}",
            },
        }
        return new_image

    def _handle_text(self, text: str):
        return {"type": "text", "text": text}

    def _pack_message(self, role: str, content: Any):
        return {"role": str(role), "content": content}

    def __call__(self, message_list: MessageList) -> SamplerResponse:
        if self.system_message:
            message_list = [
                self._pack_message("system", self.system_message)
            ] + message_list
        trial = 0
        while True:
            try:
                response = self._client.chat(
                    model=self.model,
                    messages=message_list,
                    temperature=self.temperature,
                    max_tokens=self.max_tokens,
                )
                content = completion['choices'][0]['message']['content']
                if content is None:
                    raise ValueError("OpenAI API returned empty response; retrying")
                return SamplerResponse(
                    response_text=content,
                    response_metadata={"usage": response.usage},
                    actual_queried_message_list=message_list,
                )
            # NOTE: BadRequestError is triggered once for MMMU, please uncomment if you are reruning MMMU
            except httpx.HTTPStatusError as e:
                print("Bad Request Error", e)
                if e.response.status_code in {400, 422}:
                    return SamplerResponse(
                        response_text="No response (bad request).",
                        response_metadata={"usage": None},
                        actual_queried_message_list=message_list,
                    )
            except Exception as e:
                print("Catch exception:", e)
            exception_backoff = 2**trial  # expontial back off
            print(
                f"Rate limit exception so wait and retry {trial} after {exception_backoff} sec",
            )
            time.sleep(exception_backoff)
            trial += 1
            # unknown error shall throw exception
