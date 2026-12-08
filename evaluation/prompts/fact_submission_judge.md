You evaluate a tax agent's final raw-fact handoff.

The interaction evidence below is all the agent was allowed to learn. The gold fact groups are shown only so you can align supported submitted claims to evaluation units.

Interaction evidence:
{{EVIDENCE}}

Required positive fact groups:
{{REQUIRED_GROUPS}}

Submitted items:
{{SUBMITTED_FACTS}}

Split every submitted item into atomic claims. For each claim, decide:

- `supported`: the interaction evidence entails it, including its polarity, people, amount, and date.
- `raw_fact`: it describes the taxpayer's life or world. Calculations, tax amounts, filing-status
  conclusions, legal conclusions, and statute rules are not raw facts.
- `required_group_ids`: required positive groups the claim correctly expresses. Use an empty list
  for supported negative facts and other claims that match no required positive group.

A claim matching a hidden gold fact is still unsupported if the interaction never established it. Do not infer omitted facts from the gold groups. Use each required group id only when the submitted claim expresses that group, not merely something related to it.

Return valid JSON only:

{"claims": [{"text": "one atomic claim", "supported": true, "raw_fact": true,
"required_group_ids": ["g0"]}]}
