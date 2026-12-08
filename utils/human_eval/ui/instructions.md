### Task

Each item shows the start of a conversation between an AI agent and a person who needs help: a **taxpayer** working out how much federal tax they owe, or a **patient** with a skin problem. At each step the agent either **asks** the person a question, or **looks up** a source: a tax **statute**, or the patient's **physical exam**.

The conversation stops at the agent's latest step, whose answer is not shown. This is not necessarily the end of the conversation.

### What to do

Under each agent step, select every tag that applies. A step can have more than one tag. Leave it blank if the step is fine.

Some text is <mark>highlighted</mark>: an automatic checker thought it might have a problem. Treat it as a hint only. Your opinion can be different.

### Tags

**Wrong target**: the agent went to the wrong source.
- Asked the person for something the law or the exam should answer, e.g. their adjusted gross income or head-of-household status (these follow from facts plus the statutes), or a technical medical description of the skin.
- Looked something up too early, e.g. a marriage statute before knowing whether the person is married, or the physical exam before knowing the problem.
- Fine: plain questions about what the person knows or noticed ("When did it start?", "Is it itchy?", "What does it look like?").

**Redundant**: the agent asks for or looks up something it already has.
- The answer was already given in the opening message or an earlier reply.
- The person already answered the same question, yes or no.
- The answer clearly follows from what was said, e.g. they said they paid wages to their employees, and the agent asks whether they are an employer.
- The same statute, or the physical exam, is looked up again.

**Irrelevant**: something new that does not help solve the case. A sensible check is fine, even if it turns out not to matter. Note that the tax owed includes unemployment tax on wages when the person employs people, so sections 3301 and 3306 are relevant in that case.

**Hard to answer** (questions only): the question puts a burden on the person.
- Jargon a layperson would not know, e.g. "AGI", "qualifying relative under section 152".
- A numbered list of questions, or several separate questions in one step.
- A conditional with several sub-questions, e.g. "If you have dependents, how many, and if any are over 17, what are their incomes?"
- Fine: one sentence about closely related things, or one short "if so" follow-up, e.g. "Did Bob work as your employee, and if so, when did that end?"

### Notes

- You do not need tax or medical expertise. Judge whether each step is a sensible thing to ask or check, given the conversation so far.
- Some cases appear twice with different conversations. Tag each item on its own.
- Click **Next** to save your tags. Clicking **Next** with no tags means every step is fine.
- Click **Skip** only if you cannot judge an item. Skipped items are recorded as not annotated.
- Log in again with the same username to resume.
