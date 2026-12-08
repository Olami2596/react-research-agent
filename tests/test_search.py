from src.tools.web_search import search_web


def main():
    results = search_web("Model Context Protocol AI agents")

    if results is not None:

        # Print the original query
        print(f"Search Query: {results['query']}")

        # Print the number of results
        print(f"Number of Results: {len(results['results'])}")

        print("\n" + "=" * 60)

        # Loop through and display each result
        for index, result in enumerate(results["results"], start=1):

            print(f"\nResult {index}")
            print(f"Title: {result.get('title')}")
            print(f"URL: {result.get('url')}")
            print(f"Score: {result.get('score')}")

            print("-" * 60)

    else:
        print("Search failed. Please check your API key or connection.")


if __name__ == "__main__":
    main()
