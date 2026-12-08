"""MediQ Expert prompts (github.com/stellalisy/mediQ, src/prompts.py). Derm keeps the medical wording verbatim; SARA and
Ambig-SWE swap only the domain nouns. The decision prompt returns our SUBMIT list instead of a letter choice, and the
question prompt may return a LOOKUP line, since our tasks have a lookup tool."""

RATINGS = """Choose between the following ratings:
"Very Confident" - The correct {o} is supported by all evidence, and there is enough evidence to eliminate the rest of the {rest}, so the {o} can be confirmed conclusively.
"Somewhat Confident" - I have reasonably enough information to tell that the correct {o} is more likely than other {os}, more information is helpful to make a conclusive decision.
"Neither Confident or Unconfident" - There are evident supporting the correct {o}, but further evidence is needed to be sure which one is the correct {o}.
"Somewhat Unconfident" - There are evidence supporting more than one {os}, therefore more questions are needed to further distinguish the {os}.
"Very Unconfident" - There are not enough evidence supporting any of the {os}, the likelihood of picking the correct {o} at this point is near random guessing.

Answer in the following format:
REASON: a one-sentence explanation of why you are or are not confident and what other information is needed.
DECISION: chosen rating from the above list."""

QUESTION = """If there are missing features that prevent you from picking a confident and factual answer to the inquiry, consider which features are not yet asked about in the conversation log; then, consider which missing feature is the most important to ask the {who} in order to provide the most helpful information toward a correct {decision}. You can ask about any relevant information about the {who}'s case, such as {examples}. Consider what are the common questions asked in the specific subject relating to the {who}'s known {known}, and what the best and most intuitive {expert} would ask. Ask ONE SPECIFIC ATOMIC QUESTION to address this feature. The question should be bite-sized, and NOT ask for too much at once. Make sure to NOT repeat any questions from the above conversation log. Answer in the following format:
ATOMIC QUESTION: the atomic question and NOTHING ELSE.
If the missing feature is {lookup_what} instead, answer with exactly this one line and NOTHING ELSE:
{lookup_line}
ATOMIC QUESTION: """

ANSWER = """Assume that you already have enough information from the above question-answer pairs to answer the {who} inquiry, use the above information to produce a factual conclusion. Respond with the facts you collected and relied on, in exactly this format and NOTHING ELSE:
{submit_format}
SUBMIT:
"""

TEMPLATE = """{starter}

TASK BACKGROUND:
{background}

{info_label}: {info}
CONVERSATION LOG:
{log}
QUESTION: {inquiry}
{options}YOUR TASK: {task}"""

PROMPTS = {
    "evimed_derm": {
        "system": "You are a medical doctor trying to reason through a real-life clinical case. Based on your understanding of basic and clinical science, medical knowledge, and mechanisms underlying health, disease, patient care, and modes of therapy, respond according to the task specified by the user. Base your response on the current and standard practices referenced in medical guidelines.",
        "starter": "A patient comes into the clinic presenting with a symptom as described in the conversation log below:",
        "info_label": "PATIENT INFORMATION",
        "inquiry": "Which of the candidate diagnoses best fits this patient?",
        "question_word": "Doctor Question", "answer_word": "Patient Response", "result_word": "Examination Result",
        "scale": "Medical conditions are complex, so you should seek to understand their situations across many features. First, consider which medical specialty is this patient's case; then, consider a list of necessary features a doctor would need to make the right medical judgment; finally, consider whether all necessary information is given in the conversation above. How confident are you to pick the correct option to the problem factually using the conversation log? " + RATINGS.format(o="option", rest="answers", os="options"),
        "question": dict(who="patient", decision="medical decision", examples="family history, tests and exams results, treatments already done, etc", known="symptoms", expert="doctor", lookup_what="an examination finding or test result", lookup_line="LOOKUP: physical_exam"),
    },
    "sara_ask": {
        "system": "You are a tax assistant trying to reason through a real-life tax case. Based on your understanding of the statutes you retrieve, respond according to the task specified by the user. Base your response only on the statute text you retrieve.",
        "starter": "A taxpayer asks for help with their federal income tax as described in the conversation log below:",
        "info_label": "TAXPAYER INFORMATION",
        "question_word": "Assistant Question", "answer_word": "Taxpayer Response", "result_word": "Statute Text",
        "scale": "Tax situations are complex, so you should seek to understand their situations across many features. First, consider which statute sections apply to this taxpayer's case; then, consider a list of necessary facts a tax assistant would need to compute the right tax; finally, consider whether all necessary information is given in the conversation above. How confident are you to compute the correct answer to the problem factually using the conversation log? " + RATINGS.format(o="answer", rest="answers", os="answers"),
        "question": dict(who="taxpayer", decision="tax computation", examples="income, household members, employment, payments received, etc", known="situation", expert="tax assistant", lookup_what="statute text you have not retrieved", lookup_line="LOOKUP: <section>"),
    },
    "ambig_swe": {
        "system": "You are a software engineer trying to reason through a real-life GitHub issue. Based on your understanding of the library's code and of software engineering, respond according to the task specified by the user. Base your response on the code you read and what the reporter tells you.",
        "starter": "A user reports an issue with a library as described in the conversation log below:",
        "info_label": "ISSUE SUMMARY",
        "inquiry": "What is wrong, where in the code does the change belong, and what must the fix achieve?",
        "question_word": "Engineer Question", "answer_word": "Reporter Response", "result_word": "Code Lookup Result",
        "scale": "Software issues are complex, so you should seek to understand their situations across many features. First, consider which part of the library this issue concerns; then, consider a list of necessary features an engineer would need to make the right fix; finally, consider whether all necessary information is given in the conversation above. How confident are you to determine the correct fix to the problem factually using the conversation log? " + RATINGS.format(o="fix", rest="fixes", os="fixes"),
        "question": dict(who="reporter", decision="fix", examples="the failing input, the expected and actual behavior, the version used, etc", known="problem", expert="engineer", lookup_what="something the code shows", lookup_line="LOOKUP: <query, in a format from the tool description>"),
    },
}
