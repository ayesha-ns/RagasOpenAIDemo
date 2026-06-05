from openai import OpenAI
import os

from openai.types.chat import ChatCompletionMessage

os.environ["OPENAI_API_KEY"] = ""
OpenAI.api_key = os.environ["OPENAI_API_KEY"]

def generate_response(prompt):
    client = OpenAI()

    messages = [
        ChatCompletionMessage(role="assistant", content=prompt)
    ]

    response = client.chat.completions.create(
        model = "gpt-3.5-turbo",
        messages = messages
    )

    print(response.choices[0].message.content)

generate_response("How does photosynthesis work?")