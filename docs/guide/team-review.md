# Team review

```bash
gripstream review-users add team/ lead --admin       # asks for a password (8+ characters)
gripstream review-users add team/ ann                 # one account per reviewer
gripstream review data/ --team team/ --host 0.0.0.0 --min-votes 2
gripstream review-users list team/
```

`--team STATE_DIR` turns the review dashboard into a small review server for several people:
everyone logs in, keeps their own rating, tags, notes and marks per episode, works through
review queues, and admins see how well the reviewers agree. The datasets need nothing new:
team mode writes two more sidecars next to `annotations.json`, and `annotations.json` keeps
working for training code and the dataset tools.

## Accounts

`gripstream review-users ACTION STATE_DIR [NAME]` manages accounts: `add` (with `--admin`
and `--display "Ann L."`), `passwd`, `role` (`--admin` or not), `disable`, `enable`,
`remove`, `list`. Passwords are read from a hidden prompt, or from stdin with
`--password-stdin`. Admins can also add accounts, change roles, disable accounts and reset
passwords in the dashboard (**Team**, **Accounts**), and everyone can change their own
password from the account menu. There is always at least one active admin.

`STATE_DIR` holds `users.json` (scrypt password hashes, never the passwords) and `secret.key`
(signs the session cookies), both readable only by their owner. Keep it out of the dataset
folders and out of version control.

## Roles and what people see

- **Reviewers** rate, tag, note and mark episodes. What they edit is their own review, saved
  to `reviews.json`. In blind mode (the default; `--no-blind` turns it off) a reviewer does
  not see other reviewers' ratings of an episode until they have rated it themselves, so
  the first opinion is their own; after rating, the **Team** card shows every other review,
  with their marks clickable on the timeline.
- **Admins** see every review at once, set a **final rating** (with a note) that overrides
  the votes, create and close queues, retrain the learned score, read the agreement report
  and manage accounts.

## Consensus

`annotations.json` holds the team's consensus, rewritten whenever a review changes:

1. an admin's final rating, if there is one;
2. else the majority of the ratings, once an episode has at least `--min-votes` of them;
3. else no rating (a tie stays unrated until someone breaks it or an admin decides).

Tags are the union of everyone's tags, notes are joined with each author's name, and marks
are merged. So `gripstream annotations --select not-bad`, `subset --rating good` and the
learned score all use the team's verdict without knowing about teams. Starting team mode on
a dataset that already has single-user annotations keeps them as the reviews of a reviewer
called `imported`.

## Queues

An admin creates a queue in **Team**, **Queues**: a name, which episodes (the current
filtered list, episodes nobody rated yet, episodes the quality checks flagged, disputed
episodes without a final rating, or all, optionally a random sample of N), how many ratings
each episode needs, and optionally which reviewers it is for. A reviewer picks the queue in
the top bar and presses **Next in queue** (key `q`): the server hands out the first episode
that still needs ratings and that they have not rated, and holds it for them for 20 minutes
so that two reviewers working at the same time are not sent the same episode once it has
enough people on it. **Skip** passes over an episode for now, and **Auto-next** moves on as
soon as a rating is saved (add tags and notes first). Progress shows next to the queue.

## Agreement

**Team**, **Agreement** reports, over all ratings of the dataset:

- **Krippendorff's alpha** (nominal): agreement beyond chance for any number of reviewers per
  episode, 1 perfect and 0 chance. Above 0.8 is usually called reliable, 0.67 to 0.8
  tentative; lower means the reviewers do not share one idea of good and bad yet, and the
  rating guidelines need work before the ratings train anything.
- **Pairwise agreement** and, per pair of reviewers, the share of equal ratings and **Cohen's
  kappa**.
- Per reviewer: how many episodes they rated, their share of good, and how often they agree
  with the majority of the other reviewers of the same episode.
- The **disputed** episodes (rated both good and bad), one click from the episode, where an
  admin can set the final rating.

The same numbers come from `gripstream.review.agreement(votes)` in Python.

## Running it for a team

The server is the same standard-library HTTP server as the single-user dashboard. It handles
a team of reviewers on one machine; it is not meant to face the internet.

- Bind to the network with `--host 0.0.0.0` (or the machine's address). In team mode every
  API call needs a session, so any Host name is accepted (for a reverse proxy).
- Passwords travel in the login request. Over a network, put the server behind an HTTPS
  reverse proxy (Caddy, nginx) and pass `--secure-cookie`.
- Sessions are signed cookies (HttpOnly, SameSite=Strict, 12 hours). Changing a password or
  disabling an account ends that account's other sessions. Writes must be same-origin JSON
  requests. Eight failed logins for one name from one address block it for five minutes.
- Writes are atomic (temp file and rename) and serialised per dataset, so reviewers saving at
  the same moment lose nothing.

## Checked end to end

On packed `lerobot/libero_10` (379 episodes), an admin created a queue of 8 random episodes
needing 3 ratings each in a real browser (Playwright), and three reviewers worked through it
at the same time, each with their own planned ratings. All 24 ratings landed in
`reviews.json`; blind mode hid the first reviewer's rating from the second until the second
rated; the agreement report matched a hand count (4 disputed episodes, pairwise agreement
0.67, kappa 0.33, 0.14 and 0.14, alpha 0.23, the same as an independent computation); and an
admin's final rating on a disputed episode replaced its consensus in `annotations.json`.
`tests/test_team.py` repeats the concurrency check with two reviewers writing from eight
threads.
