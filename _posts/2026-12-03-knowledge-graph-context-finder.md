---
layout: post
title: "Knowledge Graph Context Finder"
date: 2026-12-03 09:00:00 +0100
---

KGCF is a tool for finding context organized in a semantic knowledge graph, the motivation for this came from a need to have a cheap, fast and ideally local way to gather context without having to do embeddings.

The code is on GitHub: [kgcf](https://github.com/Chibuzor-IN/kgcf).

A couple projects i’m working on needed this:

- [Sherpa](https://github.com/Chibuzor-IN/sherpa): A tool that indexes codebases into semantic graphs by using an AST to identify all the code elements (functions, classes, files and folders) as nodes and the references between them as edges, and then related code gets grouped into communities recursively.
- Adam: A personal agent whose memory is organized in a knowledge graph

Compared to embedding based RAG, with KGCF we skip making network calls to embed every node (and re-embedding on graph updates) and better handle questions that would require multi-hop reasoning where it may not be easy to identify and separate all the necessary parts up front.

A semantic knowledge graph would store concepts as nodes and the relations between them as edges.

![A toy semantic knowledge graph of films, people and places](/assets/images/kgcf/toy-graph.png)

Here films, people and places are the nodes, and relations like “directed by” or “teaches at” are the edges.

KGCF starts from a given start node and does a best first search by scoring the relevance of all the neighbors to the query and visiting the most promising one, the model is small enough that it can make each decision in milliseconds on a consumer GPU (an RTX 5090). It’s also deliberately made generic so it can work on any semantic knowledge graph, it was tried on

- MetaQA - a movie knowledge base (films, actors, directors, genres) with 1–3 hop questions.
- Freebase - general-knowledge facts, with a small subgraph for each question.
- 2WikiMultiHopQA - ~239k fact triples taken from Wikipedia, with multi-hop questions.
- StaRK-Prime - a biomedical graph with about 129k nodes (diseases, drugs, genes) and 4M edges (this was only used as a validation set).
- Adam’s memory - small personal graphs, with a person at the root and the people, hobbies and topics in their life around them.
- Sherpa code graphs - 6 Python repos indexed by grouping code entities that reference each other into communities.
- Synthetic graphs - 20 small hand-built graphs with example crawls, used to sanity check the harness.

And so it can be fitted for any kind of knowledge graph and this would be done on a per app basis by rewriting queries and maybe a short fine-tune of the decision model for a very different kind of graph in some cases.

At its core KGCF is made up of a decision model, query rewriter, a priority queue and two parameters - a traverse and emission cutoff which decide which nodes are viable to explore and emit as context. The query rewriter is a Qwen3-1.7B LLM that rewrites the raw queries that come in into queries that better fit the decision model, it serves as way to account for the diversity of raw queries and transform them into a set of queries that KGCF can perform well on, and so it is possible to given a new KG ontology and input query style maintain performance on new domains. The decision model is a fine-tuned 0.8B decision model built on a Qwen3.5-0.8B base ([Kev](https://github.com/jaredpalmer/kev)) so instead of generating text, it takes in the query and current node and returns a relevance score for each of the nodes neighbors in one forward pass. As KGCF scores neighbors it adds them to a priority queue where the score of a node is the relevance score from the decision model multiplied by the parents score (kept in log space, since multiplying lots of probabilities together quickly underflows to zero). Because we score nodes individually, the only limit KGCF has is holding the priority queue in memory and not the graph size itself.

![KGCF crawling the toy graph for “Where does the director of Night Harbor work?”](/assets/images/kgcf/toy-crawl.gif)

On this toy graph KGCF emits context for a 2 hop question

The project originally started as a full sft + rl training loop on Qwen3-4B-Instruct and I tried to sft it to learn the output format and then rl it to optimally navigate graphs.

For each step instead of scoring every neighbor one decision at a time, the model got the query, a still_needed note it could rewrite, the current node and its neighbors and it output a JSON object in this shape

```json
{
  "reasoning": "The director is the link to where they work, so follow 'directed by'.",
  "scores": [
    {"node_id": "n2", "score": 0.95},
    {"node_id": "n3", "score": 0.05}
  ],
  "emit_node": false,
  "emitted_edges": ["e1"],
  "still_needed": "Where does Ada Okafor work?",
  "stop": false
}
```

I sequenced training here by first doing SFT on 20 manually built graphs and then GRPO for the RL part (GRPO is an RL training technique that works by doing multiple runs of a model on the same task and reinforces the paths that increase the reward the most compared to its peers). Setting up GRPO for this was somewhat challenging as I ran into various issues, on the setup side using [TRL](https://github.com/huggingface/trl) I had to build a custom multi-turn rollout function and custom loss and I ran into memory issues and so I had to break a lot of computations into chunks. Past this when training actually began, the model struggled with actually learning useful optimizations and most of the training time went into improving things like hallucination rates and output formatting.

The first issue I had with TRL's GRPOTrainer is that its interface assumed one prompt had one completion but because for a crawl KGCF dynamically made new prompts for each step and had multiple outputs I had to make adjustments for a couple things.

One was generation itself, TRL lets you define a custom rollout_func and here I batched the crawler runs so they went together instead of sequentially and stored the token ids, log probabilities and trajectories for each run

```python
def rollout_func(prompts: list[str], trainer: GRPOTrainer):
    manager = BatchedCrawlerManager(trainer.vllm_generation.llm)
    sampling_params = SamplingParams(max_tokens=2048, temperature=1.0, top_p=1.0, logprobs=0)
    tasks = []
    for prompt in prompts:
        task_data = json.loads(prompt)
        graph = load_graph_by_id(task_data["graph_id"])
        tasks.append((graph, task_data["query"], task_data["start_node"]))

    results = manager.crawl_batch(tasks, sampling_params)

    return {
        "prompt_ids": [r["steps"][0].prompt_ids for r in results],
        "completion_ids": [[t for s in r["steps"] for t in s.completion_ids] for r in results],
        "logprobs": [[lp for s in r["steps"] for lp in s.logprobs] for r in results],
        "trajectories": results,
    }
```

Second was loss, TRL computes loss with the same assumption as above so I had to decide how i wanted to attribute loss to each token in each step given the advantage for the whole trajectory. I went with the simplest option: every step in a crawl getting the whole trajectory’s advantage which is similar to how vanilla GRPO works by giving every token in a completion the same advantage.

```python
for step, advantage in zip(steps, advantages, strict=True):
    prompt_ids = torch.tensor(step.prompt_ids, device=device).unsqueeze(0)
    completion_ids = torch.tensor(step.completion_ids, device=device).unsqueeze(0)
    input_ids = torch.cat([prompt_ids, completion_ids], dim=1)

    new_logprobs, _, _ = self._get_per_token_logps_and_entropies(
        model=model,
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        logits_to_keep=completion_ids.size(1),
        batch_size=1,
    )
    old_logprobs = torch.tensor(step.logprobs, device=device)

    ratio = torch.exp(new_logprobs.squeeze(0) - old_logprobs)
    clipped_ratio = torch.clamp(ratio, 1 - self.epsilon_low, 1 + self.epsilon_high)
    token_losses = -torch.min(ratio * advantage, clipped_ratio * advantage)
    step_losses.append(token_losses.mean())

loss = torch.stack(step_losses).mean()
```

A memory issue i ran into was in doing backpropagation at the end of a training step, a batch of 4 rollouts can be multiple steps of up to 2048 tokens each, so I flattened the steps across trajectories and backprop them 10 at a time:

```python
def training_step(self, model, inputs, num_items_in_batch=None):
    model.train()
    inputs = self._prepare_inputs(inputs)
    total_loss = 0
    step_count = sum(len(t["steps"]) for t in inputs["trajectories"])

    with self.compute_loss_context_manager():
        for chunk in self._chunk_inputs(inputs, 10):
            chunk_loss = self.compute_loss(model, chunk, num_items_in_batch=num_items_in_batch)
            self.accelerator.backward(chunk_loss / step_count)
            total_loss += chunk_loss.detach()

    return total_loss
```

I spotted this after adding the torch profiler, which showed the loss being computed over the whole batch of multi-turn trajectories at once. I first chunked by trajectory (one backward pass each), but one long trajectory could still blow up, hence chunking by step.

Even after getting the whole thing working rollouts just took way too much time, initially a single training step (4 rollouts) took about 49s and a full run with evals about 13.5 hours, and 85–90% of that was generation. The first version generated with HF `generate` inside `unwrap_model_for_generation`, one crawl at a time and one turn at a time, and it turned out to be slow for avoidable reasons: TRL turns on gradient checkpointing and the rollout ran in training mode so the KV cache was off and every new token reprocessed the whole history, it kept full vocab logits (~151k) for every token just to read off one logprob, and LoRA dropout was on while sampling. So I split the crawler into `prepare_request` and `postprocess_turn` so a `BatchedCrawlerManager` could move every active crawl forward by one turn per vLLM call, and pointed it at the colocated vLLM engine TRL already syncs policy weights into. Since the loss uses vLLM’s sampling logprobs directly as the old policy, I also turned off TRL’s `vllm_importance_sampling_correction`, which was running an extra forward pass over the whole trajectory that never got used.

I capped crawls at 20 turns and played with the generation length a lot (4096 → 1024 → 256 tokens under HF generate, then back up to 2048 once vLLM took over).

All of that together got me:

|  | Before | After |
|---|---|---|
| Rollout speed | ~72 tok/s | ~190 tok/s (2.6×) |
| Training step | 26–74 s | 15.7–19 s |
| Full 900 step run | ~13.5 h | 4 h 46 min |

**Malformed output.** Early rollouts were full of broken JSON and made-up node ids, and the annoying part was that fixing one made the other worse: in the first run broken JSON went from 7.8% to 1.7% of crawls while crawls with at least one made-up id went from 38% to 58%. What helped:

- A strict pydantic schema for each turn (`extra="forbid"`, strict types, scores bounded to [0, 1]).
- Scores as a list of `{id, score}` objects instead of a dict keyed by node id, which made copying ids verbatim easier for the model.
- Invalid turns end the trajectory but keep their tokens, so the bad output still gets a gradient against it.
- A hallucinated neighbor id originally killed the whole trajectory. That was too harsh, so now bad ids are dropped and the trajectory only ends if every id in a turn is invalid.
- Logging invalid JSON, invalid schema and hallucination rates every batch, which became the main thing I watched.

**Reward shaping.** The reward was defined 0.6 × recall + 0.25 × precision + 0.15 × efficiency, but efficiency (visit count against the optimal count) ended up rewarding short crawls that went nowhere, so I swapped it for coverage of the optimal path’s nodes. Precision went from 1 / (1 + false positives) to true positives / emitted. Invalid trajectories first scored 0, which flattened the signal whenever most of a group failed, so now they keep partial credit scaled by 0.5 and capped at 0.5 so they can never beat a clean run, and each hallucinated id costs 10% of the reward, up to 5.

**Curriculum.** Long paths were too hard to get any reward on early on, so for every task with more than 3 hops I added 1 hop and 2 hop variants that start partway along the optimal path, with the same query and gold.

**Traversal scoring.** The frontier was ranked by the product of scores along the path, which always favours shallow nodes, so the model basically learnt to do breadth first search. I switched to the geometric mean of scores per level and then to the mean of log scores so long paths don’t underflow.

**Where it landed.** Even with all that the learning signal stayed weak. With 4 rollouts per prompt a lot of groups scored the same and gave no gradient at all (22–35% of groups in the first MetaQA run), and all three 900 step runs learnt most of what they learnt in the first epoch and then went flat at an eval reward of 0.18–0.26.

So even at a few hours a run, RL needed way more training than I could give it. By then Jev and Kev were out, and most of what my 4B model was doing was answering small yes/no questions badly in JSON, so I switched to a decision model. That took each step’s decisions from ~0.5–1.5s to ~7ms and a training run from hours to ~30 minutes.

## Training data, training in phases, and results

For the dataset, every row in it is one crawl step i.e the query, the current node and one yes/no question per neighbor shown (the gold neighbors plus a capped sample of distractors), and each answer is a binary 1/0 with 1s being neighbors that are on the golden path for the query. A row averages ~7 of these and only ~10% are 1s. The rows also still carry separate emit node and emit edge questions from an earlier design; the crawler no longer asks those, since a neighbor scoring above the emit cutoff now emits both the node and the edge to it.

Training happened in multiple phases, the first being SFT on the base 0.8b kev model on the following: MetaQA, RoG-CWQ, RoG-WebQSP, 2WikiMultiHopQA and my synthetic graphs:

| Dataset | What it is | How gold was built | Train rows |
|---|---|---|---|
| MetaQA (1–3 hop) | Movie knowledge base | Shortest path from the question’s entity to the answer, plus ~10 distractor edges per path node; split by graph cluster so train and test share no entities | 2,121 |
| RoG-CWQ | Freebase questions, each with its own subgraph | Shortest path from the question entities to each answer, up to 4 hops | 1,809 |
| RoG-WebQSP | Freebase questions, each with its own subgraph | Same as CWQ | 1,701 |
| 2WikiMultiHopQA | ~239k fact triples from Wikipedia | The question’s evidence chain | 1,500 |
| Synthetic | 20 hand-built graphs | Hand-written example crawls | 626 |
| StaRK-Prime | Biomedical graph (~129k nodes) | Shortest paths; never trained on, validation only | – |
| **Total** |  |  | **7,757 rows, ~53k neighbor questions** |

In this phase I taught the model to understand how to pick the best choice given a particular node and so crawl a graph effectively given a query.

To evaluate I run the full crawler (emit cutoff 0.5, traverse cutoff 0.1, no still needed writer) on up to 100 held out tasks per dataset and measure precision and recall over the emitted nodes and edges against gold, i.e how much of what it returned was needed and how much of what was needed it returned. While iterating I also tracked per decision AUC (how well “yes” examples rank above “no” examples), since that isn’t tied to a cutoff.

Per decision, the first fine-tune took relevance AUC from 0.61–0.87 on the base model to 0.88–1.00, including 0.88 on StaRK, which it never saw. On full crawls the knowledge graph model scored (precision / recall):

| Dataset | Precision / recall |
|---|---|
| Synthetic | 0.49 / 0.95 |
| MetaQA | 0.52 / 0.66 |
| WebQSP | 0.66 / 0.68 |
| CWQ | 0.52 / 0.62 |
| 2Wiki | 0.66 / 0.92 |
| StaRK-Prime (unseen) | 0.32 / 0.66 |
| Django code graph (file level) | – / 0.00 |

On code it was useless: on the Django graph it scored both top-level communities 0.02–0.08 for every query, so the crawl died at the root.

Afterwards I added in python repos indexed by the sherpa tool and synthetically generated issues and queries for each one

Sherpa graphs are hierarchical: the root holds the top-level communities, which hold smaller communities (found with Leiden clustering over the call/reference graph), then L1 nodes (a class plus its methods), down to L0, the individual functions and classes. Every node has an LLM-written summary, so for Django that’s 12.3k code entities sitting 5 hops below the root.

| Repo | Kind of project | Code entities |
|---|---|---|
| ansible | CLI / plugins | 5.2k |
| openlibrary | Web product | 4.1k |
| celery | Task queue | 4.1k |
| beets | Media app | 3.8k |
| scrapy | Async framework | 3.1k |
| networkx | Library | 2.8k |

For each training repo I sampled sets of target code (a single function, a class and a method, a caller and its callee, and so on) and had Claude Sonnet 4.5 write a scenario for each in 5 forms: a GitHub style issue, a title, and how / why / what questions. The rules were to describe behaviour in user terms and never name the target, a file path or a line number. Labels come free from the graph: a child is relevant if its subtree holds a target, and only the gold code gets emitted.

![Sherpa indexing its own repo: code entities from the AST, clustered into communities, summarised up to a root, then crawled from the root to a function](/assets/images/kgcf/sherpa-indexing.gif)

Sherpa run on its own repo (340 nodes). The 279 code entities are clustered into 6 top-level communities, then summarised up through L1, L2 and L3 to a single root. A crawl for “How does Sherpa build its community hierarchy?” needs 4 hops to reach `partition_wise_rollup`; on Django the same descent is 5 hops over 12.3k entities.

It took a few rounds to get here. I retrained from the released Kev 0.8B with the knowledge graph data mixed back in: the first run (2 repos, ~340 queries each) fixed the root but memorised those repos, capping it at 50 queries per repo fixed that, and the best model came from a quick ~7 minute delta run on 4 new repos plus 20% replay of everything else, on top of the capped one.

| Dataset | Before code (precision / recall) | After code (precision / recall) |
|---|---|---|
| Synthetic | 0.49 / 0.95 | 0.55 / 0.95 |
| MetaQA | 0.52 / 0.66 | 0.52 / 0.67 |
| WebQSP | 0.66 / 0.68 | 0.63 / 0.67 |
| CWQ | 0.52 / 0.62 | 0.47 / 0.60 |
| 2Wiki | 0.66 / 0.92 | 0.65 / 0.86 |
| StaRK-Prime (unseen) | 0.32 / 0.66 | 0.30 / 0.61 |
| Django code graph (file level) | – / 0.00 | 0.19 / 0.69 |

So learning code cost the knowledge graph benchmarks very little, as long as code stayed a small, capped share of the data. The uncapped first attempt cost StaRK 11 points of recall.

## Results

### Django (ContextBench)

10 Django tasks from ContextBench (commit `9ffd4ea`), where gold is the code a human marked as needed to fix the issue. The graph is Sherpa’s export with no hand edits, and every crawl starts from the real root. With only 10 tasks, differences under about ±0.08 are noise.

| Setup | File recall | File precision |
|---|---|---|
| Before code training | 0.00 | – |
| Rewritten queries | 0.69 | 0.19 |
| Raw issue text, no rewriting | 0.55 | 0.525 |
| Rewritten queries, traverse cutoff 0.02 | 0.89 | 0.10 |
| Qwen3-8B as the scorer, same graph and queue, traverse cutoff 0.01 | 0.89 | 0.04 |

So the 0.8B gets about three quarters of a Qwen3-8B judge’s recall in a fraction of the time and with more than double the precision  (about 2–5s per crawl vs about 36s).

### Adam

28 real memory filing cases on 3 small personal graphs, 8 of which should return nothing. With the knowledge graph model (before code training) at cutoff 0.5 it scored precision 0.89, recall 1.00 and F1 0.92, at about 8ms per crawl. Query style mattered more than the number of queries (measured at cutoff 0.3):

| Query set | Precision | Recall | F1 |
|---|---|---|---|
| 6 noun phrases | 0.62 | 0.79 | 0.68 |
| 4 questions | 0.63 | 0.89 | 0.69 |
| 2 names + 2 direct questions | 0.95 | 1.00 | 0.96 |

Noun phrases are precise but miss things the graph names differently (“ring muscle-ups” never reaches “CrossFit”), while questions find those but add noise. I haven’t rerun Adam on the code trained models yet.

## Final notes/conclusion

- **KGCF generalises across ontologies.** The same harness and a 0.8B decision model work on movie trivia, Freebase, Wikipedia, a biomedical graph it never trained on, a personal memory graph and code, with the fitting done mostly by rewriting queries and, for code, a short capped fine-tune.
- **Bigger models aren’t always better.** A 4B Kev fit the training data as well as the 0.8B but memorised the 12 top-level summaries of its two training repos and confidently routed the wrong way on Django.
- A great ontology is the first and biggest boost you can get. **Check the graph before blaming the model.** On Django, fixing the graph alone (edge direction, and summaries that actually name what’s inside them) took node recall from 0 to 0.47 before any code training. Swapping in Qwen3-8B as the scorer for one run is what separated “the graph isn’t walkable” from “the model doesn’t get code”.
- **Precision is the next bottleneck.** 19% file precision on Django, which is where the RL query rewriter and training the model on the states the crawler actually reaches come in.
