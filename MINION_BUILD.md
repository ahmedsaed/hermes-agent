# Fork build

This fork's `main` is an official Hermes release plus a small set of patches, and nothing else.
A machine whose checkout points here gets updates only when this branch moves.

- Base: v1.1.2 (d8778557)
- Patches (each is an open upstream PR; drop it once that PR, or another PR for the same feature, is merged and released):
  - WhatsApp: observe unmentioned group messages as context. NousResearch/hermes-agent#133418 (samuelcardillo's commits) plus our follow-ups, offered upstream as branch feat/whatsapp-observe-rebased.
  - Gateway: name the exact silence marker where allow_silence is on. Branch feat/silence-marker-hint, raised on issue #157236.
  - Telegram: rich_messages: always. NousResearch/hermes-agent#175411 (ours).

Maintenance: on each new release, reset `main` to the release tag, re-apply the patches, test, then push.
This file also keeps `main` ahead of upstream, which stops `hermes update` from syncing the fork to upstream's unreleased `main`.
