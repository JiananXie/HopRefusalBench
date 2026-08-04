# Retriever interface

The search-augmented experiments use the retrieval setup from [Search-R1](https://github.com/PeterGriffinJin/Search-R1): a local dense retriever over the 2018 English Wikipedia snapshot, with documents embedded by E5 and the top three documents returned for each query.

HopRefusalBench communicates with that retriever through the HTTP endpoint configured by `RETRIEVER_URL`, which defaults to:

```text
http://localhost:8000/retrieve
```

The endpoint must accept the following `POST` request:

```json
{
  "queries": ["first query", "second query"],
  "topk": 3
}
```

Response:

```json
{
  "result": [
    [
      {
        "document": {
          "title": "Document title",
          "contents": "Document title\nDocument body"
        },
        "score": 0.0
      }
    ],
    []
  ]
}
```

Search calls can contain multiple queries; the model-facing observation concatenates the returned documents.
