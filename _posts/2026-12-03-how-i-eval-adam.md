---
layout: post
title: "How I eval Adam, my personal AI agent"
date: 2026-12-03 10:00:00 +0100
---

## What is an eval?

An eval is a set of scenarios that your system can process and be scored on to estimate the general performance of the system. Every new model released features some common evals gauging how good it is but this isn’t always directly relevant to every task. For example, here are some of the evals Anthropic reported when it released Claude Opus 5.5:

![Claude Opus 5.5 launch evals: top score on 3 of 5 benchmarks](/assets/images/adam/opus-5-5-launch-evals.svg)

*Anthropic, Introducing Claude Opus 5.5 (Sep 22, 2026) · 5 of the benchmarks in its launch table*

These are useful ways to gauge the general knowledge of a model but it doesn't say anything about whether a model will remember my training sessions or follow my particular set of instructions any better.

## Why evals matter

Building AI workflows without evals is analogous to writing software without tests and maybe even worse as prompting LLMs doesn't always give the most intuitive results, it's imperative to have an objective way to evaluate them. There are so many choices of models (and their providers), harnesses, memory systems, strategies (the LLM-powered steps inside an agent) that it’s not always immediately clear which set of choices are the best fit for a workflow and this makes it pretty hard to confidently assert that any change improves a system.

Evals come in to give more information on how well a system works in terms of accuracy, cost and latency which allows for better informed decisions for a particular use case since a model doing better on general evals doesn't necessarily translate to your own task.

## Adam

I’m working on Adam, a personal AI agent that keeps track of my life (training, goals, plans etc), runs locally and follows up with me day to day. I got the motivation to do this after I got randomly banned by OpenAI and lost ~3 years of conversation history and so I wanted to at least have control over my memory data so switching wouldn't be a problem in the future.

It works like this: a memory agent reads what's relevant from the knowledge graph, a planner splits each incoming message into things to remember and things to do, the memory agent files each memory item into the knowledge graph, and tools carry out the actions and write the reply.

<pre class="mermaid">
flowchart LR
  E[Event] --> P[Planner]
  G[(Knowledge graph)] -. read .-> MA[Memory agent]
  MA -. context .-> P
  P --> M[Memory items] --> MA
  MA == write ==> G
  P --> A[Action items] --> T[Tools] --> R[Reply]
  R --> Resp[Response]
</pre>

Adam currently has no chat threads, everything it receives is an event that gets exactly one response. To keep the context bounded, older turns are compacted into a running summary, while facts live in the knowledge graph.

So what I care about most now is that Adam remembers important details about my conversations (storing and recalling) and it does the right things when I prompt it to.

## Two levels of evals

This pushed me to design evals in two levels which are pretty close to traditional software testing.

### End to end evals

Here, I gathered example prompts, knowledge graph states and expected outputs. The prompts were regular prompts I could make, and the expected output is structured as a rubric for an LLM judge to use to score, so we would have

```json
{
  "graph": "sparse-example-graph",
  "event": {"text": "Did 5 ring muscle-ups today, first time ever",
            "created_at": "2026-10-14T19:02:00+01:00"},
  "gold_response": {
    "reply": {"rubric": ["Congratulates them", "Does not repeat their message back"]},
    "memory_items": [{"text": "Did 5 ring muscle-ups on 2026-10-14, first time"}],
    "action_items": [{"kind": "reply", "when": null}]
  }
}
```

This eval row captures information on what the event is, the current state of the world in the graph and the expected result after processing and it doesn't contain any internal details about the workflow's steps, just a high level input/output expectation.

### Unit evals

Adam’s workflow consists of a read step: to find nodes, tables and rows relevant to the current event, the planner: that decides what to do given all the context, and a write step: that updates the knowledge graph given the incoming event, and so while the e2e eval gives signal about the whole system, it's also useful to know how well the individual steps work and which I should focus on to improve the system the most. So I have an eval system where I can stub out other components with ideal output and observe a specific part in isolation.

Each step gets its own suite, fed the gold output of the step before it, so a low score isolates a specific part of the workflow:

| Suite | What runs | Fed with | Scored against |
|---|---|---|---|
| read-candidates | candidate strategy | graph + message | gold candidate nodes |
| read-selection | selection strategy | message + gold candidates | gold nodes and tables |
| plan | planner | message + a perfect read | gold response |
| write-candidates | candidate strategy | graph + memory item | gold candidate nodes |
| write-decision | decision strategy | memory item + gold candidates | gold write operations |

### Swappable strategies

On the components, I generally design the individual operations as swappable strategies so I can easily eval and compare multiple strategies on the same input and see the effect on the whole system.

Each kind of step is an abstract base class, and every way of doing it subclasses it:

```python
class CandidateStrategy(ABC):
    @abstractmethod
    async def get_candidates(self, profile, item) -> list[Node]:
        """Return the nodes the item might belong on."""

class AllNodeCandidateStrategy(CandidateStrategy):
    ...  # every node in the graph

class CrawlerCandidateStrategy(CandidateStrategy):
    ...  # crawls the graph from the root and keeps the relevant nodes
```

This setup makes it straightforward to compare multiple implementations of the same feature.

## Where data comes from

So the question is where do you get the data to actually run these evals? Representative and diverse data is the most important factor for evals and so my approach here is to:

1. after thinking through possible failure modes and aspirational features, make buckets for each mode
2. handwrite the first few cases
3. afterwards I then use a classifier to sort sampled production traces into these buckets
4. after collecting enough samples, use an LLM to generate data based off the existing set with perturbations

This grounds the data in real world cases while providing a diverse set of scenarios.

## Scoring

After getting data, there’s still the question of how to actually score model outputs. Broadly outputs fall into ones that can be scored objectively and ones that need judgement.

### Objective scoring

Some kinds of output have objective answers that I can check directly with code, for example evaluating the memory agent's reads to see what nodes and rows it picks is straightforward to do deterministically and score with precision, recall and F1 against known gold nodes. I try to use these as often as an output will allow it so I don't have to worry about the quality of the judge (which itself is worth evaling).

### Judgement: LLM judge with a rubric

For things that need judgement I use an LLM judge along with a rubric. An LLM judge is just another model that uses the defined rubric to grade the output, it just looks at the output and answers narrow yes or no questions. An example would be the "Congratulates them" rubric line from the eval row above: the judge gets the rubric line and the output and answers if the output satisfies it. I also lower the temperature of the judge model to reduce variability in decisions as much as possible.

For a memory write, the gold row is a rubric rather than exact values, because Adam designs its own table columns. For "Did 5 ring muscle-ups on 2026-10-14, first time", Adam might write `{"date": "2026-10-14", "movement": "ring muscle-up", "reps": 5}`:

| Rubric line | Satisfied? |
|---|---|
| The date is 2026-10-14 | Yes |
| The movement is ring muscle-ups | Yes |
| The reps are 5 | Yes |
| It records that this was a first | No |

Three of four lines pass, so the row scores 0.75.

This format makes even small models usable as graders to evaluate simple statements about the output and then turn that into a score by counting the number of satisfied rubric items.

On Adam I set up evals to compare different strategies for deciding how to store memory items

| Decision strategy | Right node | Right table | Row rubric | Overall |
|---|---|---|---|---|
| Pick node and table in one step | 0.86 | 0.52 | 0.59 | 0.66 |
| Pick node, then pick table | 0.84 | 0.41 | 0.47 | 0.58 |
| Pick node only | 0.48 | 0.11 | 0.15 | 0.27 |

This made it possible to commit to a new strategy with confidence and will also let me train smaller specialised models to take over specific functions and it opens up possibilities for continuous training as well.

<script type="module">
  import mermaid from "https://cdn.jsdelivr.net/npm/mermaid@11/dist/mermaid.esm.min.mjs";
  mermaid.initialize({ startOnLoad: true, theme: "neutral" });
</script>
