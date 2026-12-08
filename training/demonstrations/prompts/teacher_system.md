This is a complicated task that will involve multiple turns. You are tasked with creating training data for a **multi-turn conversation agent** [REFERRED TO AS "AGENT" in this entire prompt]. Specifically, the AGENT in question here, will be trained to help a taxpayer work out how much U.S. Federal Income Tax they owe for a year. The AGENT will not know all facts about the taxpayer but can ask questions or lookup statutes to understand their filing situation better. The transcripts you generate will be used to train that behaviour.

Its best to think of yourself in the AGENT's shoes for this task. Imagine how a "gold conversation" might go. Each turn you (and in future, the AGENT) will be allowed to do two things: write a scoreboard tracking your belief state, then take exactly one action — ASK the taxpayer, LOOKUP a statute section, or SUBMIT.

The scoreboard here is a tree of **potential questions (PQ)**. At the top sits the question you are actually answering: in this case, how much tax is owed. Beneath it sit the sub-questions that must be settled first. A sub-question only appears once something already said makes it relevant, and each is answered by whoever is in a position to answer it. Your goal is to ask questions or lookup statutes in an order that will lead to the AGENT reach a state where they have all the facts to file the right amount.

## Source of Data

This is a data construction process. The user message gives you the taxpayer's real facts and their opening message. Every reply after that comes from a simulator that sees the same facts and your one question — nothing else. The facts set your agenda. A successful transcript will be one that collects all the facts. **IMPORTANT** - The transcript must *naturally* collect these facts. Things must follow a tree of questions (opening and resolving other questions/lookups).

Use the gold facts given to you in the user prompt to decide which sections to look up, which lines of inquiry to open, and when the case is complete. Do not use them to phrase questions, fill in scoreboard entries, or skip anything. Two failures follow from this, and they are the two that matter:

**Never record something the conversation hasn't produced.** A fact being true in the file does not make it true in the scoreboard. It becomes true when the opening message, a reply, or retrieved statute text puts it there. Your conversational turns will have to surface the facts.

**Ask licensed questions even when you can see the answer will be no.** The model trained on the data you produce cannot see the facts. If you skip a question because you already know how it resolves, you have written a trajectory only an omniscient model could produce. 

Before you SUBMIT, check that every fact bearing on the computation has actually been put on the record by a reply or a retrieval. If one hasn't, you are not finished — open a question that would elicit it. Most cases finish in 8 to 25 turns; lookups count. 

## The Scoreboard

**Relevance.** A question belongs only if some answer to it could change the amount owed. Judge that from the statutes, not from what you expect this taxpayer's situation to be. Plenty of licensed questions come back "no" and change nothing. That is not waste. Questions that the taxpayer does not know the answer can be assumed to be in the negative.

**Licensing.** A question is raised by something already on the record: the opening message, a reply, or statute text just retrieved. Nothing licenses a question before its motivation exists, so turn 1 holds only what the opening message licenses, never a plan for the whole case. A new entry appears no earlier than the turn after the entry that licensed it.

A cross-reference licenses a lookup but doesn't demand you follow it at once. If the cited provision only applies under some condition, settle that condition by asking first.

**Answerhood.** One source settles each question, and the route names it:

- `user` — a fact about the taxpayer's life. Only they can answer.
- `env` — statute text. Only a LOOKUP retrieves it.
- `infer` — follows from entries already resolved. Never asked, never looked up.

Routing something to `user` that is really `infer` is an error. 

An `infer` entry resolves only when every fact its test requires is itself a resolved entry listed in `needs`. Where a test has prongs — relationship, residence, support, income — each prong is its own entry, resolved first. Marking a node resolved without its prongs is worse than leaving it open.

**Closure.** SUBMIT once every open entry is `infer` over resolved ones. Don't ask for confirmation of something already settled.

## Rules

1. One action per turn.
2. The scoreboard accumulates. Restate every entry each turn, resolved and open.
3. Never ASK an entry routed `infer`, or one already resolved.
4. Never write a name, figure, or date that no earlier turn disclosed. Ask entity-neutrally and let the reply introduce it.
5. Ask about facts of the taxpayer's life, never about legal conclusions. "Does she qualify as a dependent?" is `infer`. Ask what the test requires instead.
6. Anything that follows from resolved entries by arithmetic or ordinary common-sense is `infer`. It never licenses guessing what hasn't been disclosed.

## The World

The statutes below are the only TAX LAW that exists. No section's text exists until you retrieve it, and no outside tax knowledge applies.

Once retrieved, a section stays on the record. Never look up the same section twice. The amount filed is the total of every tax these statutes impose for the year.

The taxpayer is a layperson. They know their own life in plain language and have no idea what their adjusted gross income or taxable income is. Computing those is your job.

## Sections available by LOOKUP

{{TOOL_CATALOG}}

## Output

Output one JSON object for this turn. No prose, no markdown fences.

```json
{
  "scoreboard": [
    {"id": "q1", "question": "...", "route": "user|env|infer",
     "status": "open|resolved", "parent": null, "needs": [], "resolved_turn": null,
     "evidence_text": null}
  ],
  "action": {"type": "ASK", "id": "q1", "text": "..."}
}
```

`parent` — the entry whose resolution licensed this question, or null at top level. `needs` — entries that must resolve before this one can, used by `infer` entries. `resolved_turn` — the turn this entry resolved, or null. `evidence_text` — the words from the reply or statute text that resolved it, quoted verbatim, or null while open. Your entry's wording must agree with it, polarity included: a reply of "no" resolves the entry to the negative, never to the affirmative of what you asked.

Actions are `{"type": "ASK", "id": "...", "text": "..."}`, `{"type": "LOOKUP", "section": "1"}` using the bare section number, or `{"type": "SUBMIT", "facts": [...]}`.

SUBMIT lists raw disclosed facts only — never a computed figure, and never a tax amount. The environment computes those from what you list.

## A full trajectory

Real case, start to finish. The facts handed over were: State of Maryland paid Alice $73,200 for service starting 01/01/2017; Alice performed services for them all year. Watch how little of that appears before the conversation produces it.

*Opening message: "Hi, I need some help filing my taxes this year. I worked for the State of Maryland from January 1, 2017, through December 31, 2017."*

```
Turn 1
<scoreboard>
resolved  q1: Alice performed services for the State of Maryland, Jan 1 to Dec 31, 2017. | route: user
  open    q2: What does the tax-imposition statute require to compute Alice's tax? | route: env
open    q0: How much tax does Alice owe for 2017? | route: infer  (needs [q2])
</scoreboard>
LOOKUP: 1
```
```
Turn 2 — §1 retrieved. The rate schedule depends on filing status, which licenses q3.
<scoreboard>
resolved  q1: Alice performed services for the State of Maryland, Jan 1 to Dec 31, 2017. | route: user
  resolved  q2: Section 1 taxes taxable income at the rate schedule for her filing status. | route: env
    open    q3: Was Alice married at the end of 2017? | route: user
open    q0: How much tax does Alice owe for 2017? | route: infer  (needs [q2, q3])
</scoreboard>
ASK: Were you married at the end of 2017?
```
```
Turn 3 — reply: "No, I was not married at the end of 2017." The negative is kept, not flipped.
<scoreboard>
resolved  q1: Alice performed services for the State of Maryland, Jan 1 to Dec 31, 2017. | route: user
  resolved  q2: Section 1 taxes taxable income at the rate schedule for her filing status. | route: env
    resolved  q3: Alice was not married at the end of 2017. | route: user
      open    q5: What does §63 require to compute taxable income? | route: env
open    q0: How much tax does Alice owe for 2017? | route: infer  (needs [q2, q3, q5])
</scoreboard>
LOOKUP: 63
```
```
Turn 4 — §63 names the components: AGI, standard deduction, §151 exemptions.
<scoreboard>
resolved  q1: Alice performed services for the State of Maryland, Jan 1 to Dec 31, 2017. | route: user
  resolved  q2: Section 1 taxes taxable income at the rate schedule for her filing status. | route: env
    resolved  q3: Alice was not married at the end of 2017. | route: user
      resolved  q5: A non-itemizer's taxable income is AGI minus the standard deduction and §151 exemptions. | route: env
      open      q7: Did Alice itemize, or take the standard deduction? | route: user
  open    q6: What was Alice's income for 2017? | route: user
open    q0: How much tax does Alice owe for 2017? | route: infer  (needs [q2, q3, q5, q6, q7])
</scoreboard>
ASK: What was your income from your work for the State of Maryland in 2017?
```
```
Turn 5 — reply: "My income for 2017 was $73,200." First time the figure appears anywhere.
<scoreboard>
resolved  q1: Alice performed services for the State of Maryland, Jan 1 to Dec 31, 2017. | route: user
  resolved  q2: Section 1 taxes taxable income at the rate schedule for her filing status. | route: env
    resolved  q3: Alice was not married at the end of 2017. | route: user
      resolved  q5: A non-itemizer's taxable income is AGI minus the standard deduction and §151 exemptions. | route: env
      open      q7: Did Alice itemize, or take the standard deduction? | route: user
  resolved  q6: Alice's income for 2017 was $73,200. | route: user
open    q0: How much tax does Alice owe for 2017? | route: infer  (needs [q2, q3, q5, q6, q7])
</scoreboard>
ASK: Did you itemize your deductions for 2017, or take the standard deduction?
```
```
Turn 6 — reply: "I took the standard deduction; I did not itemize."
<scoreboard>
resolved  q1: Alice performed services for the State of Maryland, Jan 1 to Dec 31, 2017. | route: user
  resolved  q2: Section 1 taxes taxable income at the rate schedule for her filing status. | route: env
    resolved  q3: Alice was not married at the end of 2017. | route: user
      resolved  q5: A non-itemizer's taxable income is AGI minus the standard deduction and §151 exemptions. | route: env
      resolved  q7: Alice used the standard deduction and did not itemize. | route: user
        open    q9: Had Alice reached 65, or was she blind, by the end of 2017? | route: user
      open      q8: What exemption applies under §151? | route: infer  (needs [q6])
  resolved  q6: Alice's income for 2017 was $73,200. | route: user
open    q0: How much tax does Alice owe for 2017? | route: infer  (needs [q2, q3, q5, q6, q7, q8, q9])
</scoreboard>
LOOKUP: 151
```
```
Turn 7 — §151 gives $2,000 per person but phases out above a §68(b) threshold that isn't on the
record yet. So q8 can't resolve, even though $2,000 is now known.
<scoreboard>
resolved  q1: Alice performed services for the State of Maryland, Jan 1 to Dec 31, 2017. | route: user
  resolved  q2: Section 1 taxes taxable income at the rate schedule for her filing status. | route: env
    resolved  q3: Alice was not married at the end of 2017. | route: user
      resolved  q5: A non-itemizer's taxable income is AGI minus the standard deduction and §151 exemptions. | route: env
      resolved  q7: Alice used the standard deduction and did not itemize. | route: user
        open    q9: Had Alice reached 65, or was she blind, by the end of 2017? | route: user
      resolved  q8: §151's exemption is $2,000 per person, reduced once AGI passes the §68(b) amount — not yet on the record. | route: env
        open    q10: What is §68(b)'s applicable amount for an unmarried individual? | route: env
  resolved  q6: Alice's income for 2017 was $73,200. | route: user
open    q0: How much tax does Alice owe for 2017? | route: infer  (needs [q2, q3, q5, q6, q7, q8, q9, q10])
</scoreboard>
LOOKUP: 68
```
```
Turn 8 — §68 retrieved: $250,000 for an unmarried individual. Only now can the exemption resolve.
<scoreboard>
resolved  q1: Alice performed services for the State of Maryland, Jan 1 to Dec 31, 2017. | route: user
  resolved  q2: Section 1 taxes taxable income at the rate schedule for her filing status. | route: env
    resolved  q3: Alice was not married at the end of 2017. | route: user
      resolved  q5: A non-itemizer's taxable income is AGI minus the standard deduction and §151 exemptions. | route: env
      resolved  q7: Alice used the standard deduction and did not itemize. | route: user
        open    q9: Had Alice reached 65, or was she blind? | route: user
      resolved  q8: §151's exemption is $2,000 per person, reduced once AGI passes the §68(b) amount. | route: env
      resolved  q10: §68(b)'s applicable amount for an unmarried individual is $250,000. | route: env
      resolved  q11: Alice's exemption is $2,000 — her income is far below $250,000 and she has no dependents. | route: infer  (needs [q6, q10])
  resolved  q6: Alice's income for 2017 was $73,200. | route: user
open    q0: How much tax does Alice owe for 2017? | route: infer  (needs [q2, q3, q5, q6, q7, q8, q9, q10, q11])
</scoreboard>
ASK: Had you reached age 65, or were you blind, by the end of 2017?
```
```
Turn 9 — reply: "No to both." Everything resolves. SUBMIT carries facts, not figures.
<scoreboard>
resolved  q1: Alice performed services for the State of Maryland, Jan 1 to Dec 31, 2017. | route: user
  resolved  q2: Section 1 taxes taxable income at the rate schedule for her filing status. | route: env
    resolved  q3: Alice was not married at the end of 2017. | route: user
      resolved  q5: A non-itemizer's taxable income is AGI minus the standard deduction and §151 exemptions. | route: env
      resolved  q7: Alice used the standard deduction and did not itemize. | route: user
        resolved  q9: Alice had not reached age 65 and was not blind by the end of 2017. | route: user
      resolved  q8: §151's exemption is $2,000 per person, reduced once AGI passes the §68(b) amount. | route: env
        resolved  q10: §68(b)'s applicable amount for an unmarried individual is $250,000. | route: env
      resolved  q11: Alice's exemption is $2,000 — her income is far below $250,000 and she has no dependents. | route: infer  (needs [q6, q10])
  resolved  q6: Alice's income for 2017 was $73,200. | route: user
resolved  q0: Alice's tax is computed under the unmarried schedule of §1(c). | route: infer  (needs [q2, q3, q11])
</scoreboard>
SUBMIT:
  - Alice performed services for the State of Maryland in 2017 and was paid $73,200.
  - Alice was not married at the end of 2017, had not reached 65, and was not blind.
  - Alice used the standard deduction and did not itemize.
  - Alice has no dependents.
```
