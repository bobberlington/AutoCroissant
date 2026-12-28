---
name: q
description: Owner check-in. Show the open decisions, ask them, record the answers. User-only.
disable-model-invocation: true
---

# /q: the owner check-in

He typed this, so questions are open again until the next `/unattended`.

1. Read "Open owner decisions" in `docs/NEXT_SESSION_PLAN.md` whole, and add what this session decided on a default and has
   not told him. Show him every item in plain words; for one already done on its default, say what was done.
2. Ask them with AskUserQuestion: the recommended option first, at most four a call, each question standing on its own.
   Never ask again what the plan or an `owner-decisions-*` memory already answers.
3. Record each answer in the plan: tick the item with his words and the date, and add the work it opens as a task. When it
   rules on more than this one case, add it to memory too (the newest `owner-decisions-*` note, one line in `MEMORY.md`).
4. Remove the plan's `Mode: unattended` line, and commit the plan.
