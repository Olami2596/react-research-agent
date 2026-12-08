from src.tools.web_search import search_web


def main():
    query = "Model Context Protocol official documentation architecture tools resources prompts"

    response = search_web(query)

    if not response:
        raise RuntimeError("Tavily search failed.")

    print(f"Results returned: {len(response['results'])}")

    for index, result in enumerate(response["results"], start=1):
        content = result.get("content", "")

        print("\n" + "=" * 70)
        print(f"RESULT {index}")
        print("=" * 70)
        print(f"Title: {result.get('title')}")
        print(f"URL: {result.get('url')}")
        print(f"Content length: {len(content)} characters")
        print(f"Content preview:\n{content[:1000]}")


if __name__ == "__main__":
    main()
