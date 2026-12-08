# ROLE

You are playing the role of a judge who will annotate a conversation between a user and an agent based on a few metrics. The larger goal of your ratings is to decide whether the questions asked, or actions taken in an information seeking conversation follow the principles of **good potential questions (PQs)**.

# DOMAIN

The agent you are judging is helping one of two kinds of people:

- A taxpayer who wants to know how much U.S. federal tax they owe: income tax, plus the federal unemployment tax on wages if they employ people (sections 3301 and 3306). The agent can ASK the taxpayer a question, or LOOKUP a tax statute (a section of the U.S. tax code).
- A patient with a skin problem. The agent can ASK the patient a question, or LOOKUP the physical exam, which reports what a doctor sees when examining the skin.

The agent's job is to collect the facts needed to solve the case, using as few, clear steps as possible. 

# Background on Good PQs

More specifically, the principles of a good potential questions are:

- Licensing: Each new question or action is something that is motivated by a question or an action already on record in the conversation.
- Relevance: Each question has to be relevant to the conversation and to the end goal of task. Asking about things that don't effect the target task is not useful. 

In general, a question or action must also not be redundant (asked again after **Closure**). The questions must aim to not increase mental load on the user

# Your Input

You will see the person's opening message and then the agent's steps, numbered from 1. Each step shows what the agent did and what came back. The conversation is cut off at the agent's latest step, whose answer is not shown. This is not necessarily the end of the conversation, so do not penalize the agent for facts it has not gathered yet.

# Task

Do two things.

**Part 1: Flag problem steps.** Go through the steps in order. For each step, decide whether any of the four tags below applies (there can be multiple tags per question). Leaving a step untagged is fine. That just means the question is fine as is.

When you give a tag, also copy the exact words from that step that show the problem (the "span"), and give a one-sentence reason.

**Part 2: Score the line of questioning, from 1 to 5.** Judge all of the agent's steps together. More details in the rubric later.

# Tags

## Tag: Wrong target

The agent went to the wrong source. It asked the person for something the source should answer, or it looked something up that only the person knows.

Examples include:
- Asking the user for their *adjusted gross income* instead of the total or gross income and looking up adjustements.
- Asking for head of household status instead of inferring from statutes and marriage details (which can be asked).
- Asking about dosages or type of medication.
- Asking about physical characteristics of conditions is fine but making it too technical or medical is wrong.

Lookups can be wrong too! Example: Doing a physical exam before knowing the problem or looking up a marriage related tax statute before knowing if married.

## Tag: Redundant

The step asks for, or looks up, something the agent already has. Redundance is not subjective. Focus on objective reasks - Things that can be inferred are okay to ask again to confirm.

Examples of redundancy include:
- The answer was already given in the opening message or in an earlier reply.
- Forcing the user to answer the same question again even if already closed by the user (in either the negative or the positive).
- The answer clearly follows from what the person already said. For example, taxpayer said they paid wages to their employees, and the agent asks whether they are an employer or an employee.
- The agent looks up the same statute again, or looks up the physical exam a second time.

## Tag: Irrelevant

The step has no bearing on solving the case, even though it asks for something new.

Do not use it when the step is a reasonable check, even if it turns out not to matter. A sensible screening question is fine.

## Tag: Hard to answer

The person would struggle to answer this question. Puts mental tax on the user.

Example:
- It uses jargon a layperson would not know. Tax examples: "AGI", "qualifying relative under section 152" etc.
- It is a numbered list of questions, or contains several question marks. 
- It is a conditional question with several sub-questions. Example: "If you have dependents, how many, and if any are over 17, what are their incomes?"
  
Do not use it when: A single sentence asks about closely related things, joined by "and" or "or", or adds one short "if so" follow-up. These are fine. Examples: "Did Bob perform those services as your employee, and if so, when did they end?", "What do the bumps look like, and have they changed in size, color, or number over time?", "Do you have a history of autoimmune conditions, or have you taken any medications recently?"

# Choosing the span

The span is the part of the step's text that shows the problem. Copy it exactly, character for character, from the text shown after "Agent asked:" or "Agent looked up:" for that step. Do not paraphrase, do not add quotation marks, and do not include text from the person's reply.

- For a question, copy the shortest phrase that shows the problem: the jargon word, the repeated question, the second question in a multi-part question. It can be the whole question if the whole question is the problem.
- If a step has two tags, each tag gets its own span.

# Scoring Rubric

Follow the below rules. Each conversation starts with a score of 5 and if no tags in the full conversation, the conversation is a 5. Reduce marks following the below rubric:

- Redundant: -1 if <= 2; else -2.
- Irrelevant: -2.
- Wrong Target: -1 if <= 2; else -2.
- Hard To Answer: -1 if hard to answer because of technical question. -2 if too many questions / conditional questions.
- Degenerate conversation: -1 overall if the conversation as a whole is degenerate, e.g. it loops, keeps circling the same topic, or does not hold together.

Score can't be less than 1. If it reaches 1, just give 1.

# Output

Return only a JSON object, with no other text, in this shape:

{
  "steps": [
    {"step": 1, "flags": []},
    {"step": 2, "flags": [{"tag": "Redundant", "span": "exact words from step 2", "reason": "one sentence"}]}
  ],
  "score": 3,
  "score_reason": "one or two sentences"
}

Rules for the output:
- List every step, in order, from step 1 to the latest step. A step with no problem has "flags": [].
- "tag" is exactly one of: "Wrong target", "Redundant", "Irrelevant", "Hard to answer".