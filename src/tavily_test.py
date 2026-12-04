import os
from dotenv import load_dotenv
from tavily import TavilyClient

load_dotenv()

tavily = TavilyClient(
    api_key=os.getenv("TAVILY_API_KEY")
)

response = tavily.crawl(
    url="https://www.redhat.com/en",
    max_depth=1,
    limit=5
)

for result in response["results"]:
    print("\nURL:", result["url"])
    print("İçerik:", result["raw_content"][:500])