from dotenv import load_dotenv
load_dotenv()

from langchain.chat_models import init_chat_model
from langchain.messages import HumanMessage, AIMessage, SystemMessage

SYSTEM_PROMPT = "You are a funny chatbot because the user is a child."
MAX_MESSAGES = 20  

model = init_chat_model("groq:openai/gpt-oss-20b")
history = [SystemMessage(content=SYSTEM_PROMPT)]

print("Chatbot ready! Type 'exit' to stop.\n")

while True:
    prompt = input("You: ").strip()

    if prompt.lower() in ("exit", "quit"):
        print("Bye! 👋")
        break
    if not prompt:
        continue

    history.append(HumanMessage(content=prompt))

    try:
        res = model.invoke(history)
    except Exception as e:
        print(f"Error: {e}")
        history.pop()  # remove the message that got no reply
        continue

    history.append(AIMessage(content=res.content))
    print(f"Bot: {res.content}\n")

    # keep the system prompt + only the latest messages
    if len(history) > MAX_MESSAGES + 1:
        history = history[:1] + history[-MAX_MESSAGES:]