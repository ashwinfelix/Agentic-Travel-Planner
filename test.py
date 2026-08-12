from langchain_openai import ChatOpenAI
import httpx

client = httpx.Client(verify=False)

llm = ChatOpenAI(
    base_url="https://genailab.tcs.in",
    model="genailab-maas-sonnet-4.6",
    api_key="sk-cXAcjuHUcA3RoPPr-5Db_A",
    http_client=client
)

print(llm.invoke("Reply with 'This worked' inone sentence along  with the current time. testing").content)