# LangGraph Learning Journey: My First Parallel Workflow (Essay Evaluator)

This repository is the next step in my LangGraph learning journey. In my [first project](https://github.com/minahilehsan27/langgraph-foundations) I built a **sequential** workflow (a BMI calculator) and learned the basics: state, nodes, edges, `START`/`END` and `compile()`.

This time I built a **parallel** workflow. An essay is sent to **three LLM evaluators at the same time**, each judging a different criterion. A final node then combines their feedback into one overall feedback and an overall score. I also wrapped the workflow in a **Streamlit web app**, so anyone can paste or upload an essay and see the results.

## 🎥 Demo

<!-- Replace the line below: edit this README on github.com, drag your .mp4 into the editor,
     and GitHub inserts a https://github.com/user-attachments/assets/... link that plays inline. -->
https://github.com/user-attachments/assets/REPLACE_WITH_YOUR_VIDEO

## The workflow graph

![Essay evaluator workflow graph](assets/workflow_graph.png)

`START` fans out to three evaluator nodes that run **in parallel**. `Final Evaluation` fans them back in: it waits until all three have finished, then writes the overall feedback and average score.

## Table of Contents

1. [What is a Parallel Workflow?](#1-what-is-a-parallel-workflow)
2. [New Concepts I Learned](#2-new-concepts-i-learned)
   - [Fan-out and fan-in](#21-fan-out-and-fan-in)
   - [Supersteps: how LangGraph runs nodes in parallel](#22-supersteps-how-langgraph-runs-nodes-in-parallel)
   - [Reducers: when several nodes write to the same key](#23-reducers-when-several-nodes-write-to-the-same-key)
   - [Structured output](#24-structured-output)
3. [My Project: Essay Evaluator](#3-my-project-essay-evaluator)
4. [The Streamlit App](#4-the-streamlit-app)
5. [Project Structure](#5-project-structure)
6. [How to Run](#6-how-to-run)
7. [What I Learned](#7-what-i-learned)
8. [Next Steps](#8-next-steps)

---

## 1. What is a Parallel Workflow?

In a **sequential** workflow, nodes run one after another: A → B → C. That makes sense when each step needs the result of the previous one (I needed the BMI before I could label it).

In a **parallel** workflow, several nodes start from the same point and run **at the same time**, because they don't depend on each other. Their results are then combined by a later node.

```
                 ┌──► [ Evaluate Language ] ──┐
                 │                            │
 START ──────────┼──► [ Evaluate Analysis ] ──┼──► [ Final Evaluation ] ──► END
                 │                            │
                 └──► [ Evaluate Clarity  ] ──┘
```

Judging an essay's language, its depth of analysis and its clarity of thought are **independent tasks**: none of them needs the others' results. Running them in parallel means the total time is roughly the time of the **slowest** evaluator, not the **sum** of all three.

| | Sequential | Parallel |
|---|---|---|
| Shape | A chain: A → B → C | A fan-out and fan-in: A → (B, C, D) → E |
| When to use | Each step needs the previous step's output | Steps are independent of each other |
| Total time | Sum of all steps | Roughly the slowest branch, plus the steps before and after |
| New thing to handle | Nothing special | Several nodes may write to the **same** state key at once |

## 2. New Concepts I Learned

### 2.1 Fan-out and fan-in

There is no special "parallel" command in LangGraph. Parallelism comes from **how the edges are drawn**:

- **Fan-out:** add several edges **from the same node**. All their targets run in parallel.
- **Fan-in:** add several edges **into the same node**. That node waits until every incoming branch has finished.

```python
# Fan-out: START -> three evaluators
graph.add_edge(START, 'Evaluate Language')
graph.add_edge(START, 'Evaluate Analysis')
graph.add_edge(START, 'Evaluate Clarity')

# Fan-in: three evaluators -> one final node
graph.add_edge('Evaluate Language', 'Final Evaluation')
graph.add_edge('Evaluate Analysis', 'Final Evaluation')
graph.add_edge('Evaluate Clarity',  'Final Evaluation')
```

### 2.2 Supersteps: how LangGraph runs nodes in parallel

LangGraph executes a graph in **supersteps**. In each superstep it runs **every node that is ready**, at the same time, and only then applies their state updates.

| Superstep | Nodes that run | State after the step |
|---|---|---|
| 1 | Evaluate Language, Evaluate Analysis, Evaluate Clarity (**together**) | three feedbacks + three scores |
| 2 | Final Evaluation | overall feedback + average score |

This is why `Final Evaluation` can safely read all three feedbacks: it only runs in the superstep **after** all three evaluators have finished.

### 2.3 Reducers: when several nodes write to the same key

This was the most important lesson of this project.

Each evaluator returns a score, and I wanted all three scores in **one** state key. But the three nodes write to that key **in the same superstep**. By default, LangGraph doesn't know how to combine three values for one key, so it raises an `InvalidUpdateError` instead of silently overwriting one score with another.

A **reducer** solves this. It is a function, attached to the key with `Annotated`, that tells LangGraph how to merge a new value into the existing one.

**My first version** used `operator.add`, which concatenates lists:

```python
individual_score: Annotated[list[int], operator.add]
# node 1 returns [7], node 2 returns [9], node 3 returns [9]  ->  [7, 9, 9]
```

It worked, but when I ran it I noticed a problem: the language feedback said **9/10**, yet the list started with **7**. Parallel nodes can finish in any order, so a plain list **doesn't record which score belongs to which criterion**. For the average this doesn't matter, but in the UI I need to show "Language: 9/10" next to the right feedback.

**My improved version** stores the scores in a **dict** and merges them with `operator.or_` (the `|` operator, which merges two dicts):

```python
individual_scores: Annotated[dict[str, float], operator.or_]
# {'language': 9} | {'analysis': 7} | {'clarity': 9}
#   ->  {'language': 9, 'analysis': 7, 'clarity': 9}
```

Each score now carries its own label, whatever order the nodes finish in.

### 2.4 Structured output

I want each evaluator to return **feedback text** and a **score from 0 to 10**. If I just ask an LLM for "feedback and a score", it is right most of the time, but sometimes it returns `"SEVEN"` or `"7/10"`, which my code can't use reliably.

**Structured output** fixes this. I define a schema with Pydantic, and LangChain sends it to the model so its reply is returned as a validated Python object:

```python
class EvaluationSchema(BaseModel):
    feedback: str = Field(description='Detailed feedback on the essay for this criterion')
    score: float = Field(description='Score out of 10; half points such as 6.5 are allowed', ge=0, le=10)

evaluator = llm.with_structured_output(EvaluationSchema)
output = evaluator.invoke(prompt)
output.feedback   # str
output.score      # a number, guaranteed between 0 and 10
```

**A bug I hit:** my first schema used `score: int`. When I switched to Groq, one evaluation failed with `Tool call validation failed: /score: expected integer, but got number`. The model had given the essay **5.5**. Groq checks the reply against the schema and rejects it if the type doesn't match. The schema is a contract the model must follow exactly, so it has to allow the answers a fair evaluator would really give. Changing it to `float` and saying in the description that half points are allowed fixed it.

## 3. My Project: Essay Evaluator

**Files:** [`essay_workflow.ipynb`](essay_workflow.ipynb) (my step-by-step learning notebook) and [`workflow.py`](workflow.py) (the cleaned-up version that the app uses).

### Goal

Given an essay:

1. evaluate its **language quality**, **depth of analysis** and **clarity of thought** in parallel, each with feedback and a score out of 10,
2. combine the three feedbacks into one **overall feedback**, and
3. compute the **overall score** as the average of the three scores.

### The LLM

I first ran this on my laptop with **Qwen 3.5 (4B)** through **Ollama**, like my BMI project. It worked, but one evaluation took a very long time: a small model on a laptop is slow, and the four LLM calls added up.

So I switched to **Groq**, a cloud API that serves open models very fast, with a free tier. The model is `openai/gpt-oss-120b`, and the same evaluation now takes a few seconds. Only the LLM setup changed. The graph, state and nodes stayed the same, which shows how cleanly LangChain separates the model from the workflow.

```python
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()  # reads GROQ_API_KEY from .env, so the key never appears in the code
llm = ChatGroq(model="openai/gpt-oss-120b", temperature=0)
```

### Step by step: what I did

**Step 1: Define the state.** All the data the workflow carries:

```python
class EssayState(TypedDict):
    essay: str
    language_feedback: str
    analysis_feedback: str
    clarity_feedback: str
    overall_feedback: str
    individual_scores: Annotated[dict[str, float], operator.or_]   # reducer, see 2.3
    avg_score: float
```

Each evaluator writes to **its own** feedback key, so those need no reducer. Only `individual_scores` is shared by all three, so only it needs one.

**Step 2: Write the three evaluator nodes.** Each one asks the structured LLM about one criterion and returns its feedback and its labelled score:

```python
def evaluate_language(state: EssayState):
    prompt = f"... Evaluate ONLY the language quality of the essay below ... <essay>{state['essay']}</essay>"
    output = evaluator.invoke(prompt)
    return {'language_feedback': output.feedback,
            'individual_scores': {'language': output.score}}
```

`evaluate_analysis` and `evaluate_clarity` follow the same pattern with their own criterion. The prompts ask for 4 to 6 sentences covering strengths and improvements. The essay goes inside `<essay>` tags, so the model treats it as text to evaluate rather than instructions to follow.

**Step 3: Write the final node.** It uses the **plain** LLM, not the structured one, because it only needs to write text. The overall score is **calculated in Python**, not guessed by the model:

```python
def final_evaluation(state: EssayState):
    overall_feedback = llm.invoke(prompt_with_all_three_feedbacks).content
    scores = state['individual_scores']
    avg_score = round(sum(scores.values()) / len(scores), 2)
    return {'overall_feedback': overall_feedback, 'avg_score': avg_score}
```

**Step 4: Build the graph** with fan-out from `START` and fan-in to `Final Evaluation` (see 2.1), then `compile()`.

**Step 5: Run it.**

```python
result = workflow.invoke({'essay': essay})
result['individual_scores']   # {'analysis': 7, 'clarity': 9, 'language': 9}
result['avg_score']           # 8.33
result['overall_feedback']    # a summary paragraph + the 3 most important improvements
```

**Step 6: Visualize the graph.**

```python
from IPython.display import Image
Image(workflow.get_graph().draw_mermaid_png())
```

Running `python workflow.py` saves this image to `assets/workflow_graph.png`, which this README and the app both display.

## 4. The Streamlit App

[`app.py`](app.py) turns the workflow into a small web app:

- **Input:** paste an essay or upload a `.txt`, `.pdf` or `.docx` file.
- **Workflow graph:** shown next to the input, so you can see what is about to run.
- **Live progress:** the app uses `workflow.stream(...)` instead of `invoke(...)`, so each node is reported the moment it finishes. You can watch the three evaluators complete in parallel, then the final node run.
- **Results:** the overall score, a card for each criterion with its score and feedback, the overall feedback, and a button to download the report as Markdown.

```python
# stream_mode="updates" tells us which node just finished
for mode, chunk in workflow.stream({'essay': essay}, stream_mode=['updates', 'values']):
    ...
```

<!-- Optional: add a screenshot of the results page here, e.g. ![App screenshot](assets/app_screenshot.png) -->

## 5. Project Structure

```
├── app.py                  # Streamlit UI
├── workflow.py             # LangGraph workflow (state, nodes, graph), shared by app and notebook
├── essay_workflow.ipynb    # Learning notebook, built step by step
├── assets/
│   └── workflow_graph.png  # Graph image (regenerate with: python workflow.py)
├── requirements.txt
├── .env.example            # Template for your Groq API key
└── .gitignore              # Keeps .env and venv/ out of git
```

## 6. How to Run

**Prerequisite:** a free Groq API key from [console.groq.com/keys](https://console.groq.com/keys).

```bash
# 1. Clone the repository
git clone https://github.com/minahilehsan27/essay_evaluator.git
cd essay_evaluator

# 2. Create and activate a virtual environment
python -m venv venv
# Windows
venv\Scripts\activate
# macOS / Linux
source venv/bin/activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Add your API key
#    Copy .env.example to .env and paste your key after GROQ_API_KEY=

# 5a. Run the web app
streamlit run app.py

# 5b. Or open the notebook
jupyter notebook essay_workflow.ipynb
```

The app opens at `http://localhost:8501`. To try a different Groq model, set `GROQ_MODEL` in `.env`.

## 7. What I Learned

- A parallel workflow is built with **edges**, not a special command: several edges out of one node is a **fan-out**, several edges into one node is a **fan-in**.
- LangGraph runs nodes in **supersteps**. Every ready node runs at the same time, and a fan-in node waits for all of its incoming branches.
- When parallel nodes write to the **same key**, I need a **reducer**. Without one, LangGraph raises an error instead of losing data.
- Parallel nodes can finish **in any order**. A list reducer loses which value came from which node, while a dict reducer (`operator.or_`) keeps each score labelled. I found this by actually looking at my output, not by reading about it.
- Giving each parallel node **its own key** (like `language_feedback`) avoids the need for a reducer at all.
- **Structured output** with Pydantic makes LLM replies reliable: a real number between 0 and 10, not "SEVEN".
- The schema must match what the model will really answer. `int` failed as soon as the model gave a half point (5.5), so I changed it to `float`.
- Calculations should be done in **code**, not by the LLM. The average score is computed in Python.
- Changing the model (Ollama → Groq) only changed the LLM setup. The graph stayed exactly the same.
- A small local model is free and private, but slow for several calls. A hosted API like Groq is much faster, which matters once there is a UI and a real user waiting.
- API keys belong in a `.env` file that is listed in `.gitignore`, never in the code.
- `workflow.stream()` lets a UI show progress node by node, which makes the parallel execution visible.

## 8. Next Steps

- **Conditional workflow:** route weak essays (low score) to a "rewrite suggestions" node.
- **Iterative workflow (evaluator–optimizer):** let an LLM revise the essay and re-evaluate it until the score passes a threshold.
- Let the user choose the criteria and their weights for the overall score.

---

*Built as part of my LangGraph learning journey.*
