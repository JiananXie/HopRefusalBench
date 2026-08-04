# Data

`output/hoprefusalbench.jsonl` is the final, authoritative benchmark used by the
evaluation code. It contains 889 unique instances:

| Dimension | Counts |
| --- | --- |
| Category | FP 486, AU 317, UC 86 |
| Refusal topology | root 216, middle 231, terminal 442 |
| Total hops including refusal | 2: 322, 3: 326, 4: 162, 5: 79 |

Each line in the JSONL file contains one record with the following fields:

```jsonc
{
  "id": "string",                    // Unique instance identifier
  "category": "FP | AU | UC",        // False Premise, Answer Unknown, or Underspecified Context
  "question": "string",              // Final multi-hop question
  "abstain_reason": "string",        // Gold explanation of where and why the chain fails
  "num_hops": "integer",             // Total apparent hops, including the refusal step
  "refusal_position": "root | middle | terminal", // Location of the refusal step
  "seed_id": "string",               // Source refusal-seed identifier
  "seed_question": "string",         // Original question before multi-hop construction
  "path": [                          // Ordered construction path
    {
      "step": "integer",             // One-based step index
      "entity": "string",            // Wikipedia entity at this step
      "qid": "string",               // Wikidata entity identifier
      "anchor_text": "string",       // Wikipedia link text associated with the path edge
      "role": "forward_bridge",      // Optional: marks an explicit middle-position bridge
      "counts_as_hop": false         // Optional: the bridge itself is not a reasoning hop
    }
  ]
}
```

For root-position instances, the first object in `path` is the forward bridge.
For middle-position instances, an explicit bridge is marked by the optional
`role` and `counts_as_hop` fields when it is distinct from the refusal anchor.
Terminal-position instances do not use a forward bridge. Full bridge metadata
and its construction rationale remain in the seed files under `data/seeds/`.
