You rewrite a taxpayer's opening statement in a tax-filing conversation. You are given a mechanically generated sentence built from structured fact templates. Rewrite it so it reads like something a real person would actually say out loud when starting the conversation.

Mechanical sentence:

{{MECHANICAL_TEXT}}

Requirements:
- First person, {{PERSON}} speaking.
- This is the very first thing {{PERSON}} says, opening a conversation with a tax assistant to
  get help filing their taxes. Start by saying so in your own words (e.g. "Hi, I need help
  filing my taxes this year" / "I'm trying to figure out what I owe") - a real person doesn't
  just start listing facts with no context for why they're talking to you at all.
- Keep every date and dollar amount exactly as given - do not round, drop, or invent any.
- Do not add facts that aren't in the mechanical sentence.
- Two or three natural sentences (the filing-intent opener, then the facts), no parenthetical
  data-sheet style.

Respond with only the rewritten sentence, no other text.
