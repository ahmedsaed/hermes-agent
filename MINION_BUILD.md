# Fork build

This fork's `main` is an official Hermes release plus a small set of patches, and nothing else.
A machine whose checkout points here gets updates only when this branch moves.

- Base: v1.1.1 (4f198968)
- Patches:
  - WhatsApp: observe unmentioned group messages as context. Upstream PR NousResearch/hermes-agent#133418 (commits by samuelcardillo, resolved onto v1.1.1). Drop when it, or another PR for the same feature, is merged and released.

Maintenance: on each new release, reset `main` to the release tag, re-apply the patches, test, then push.
This file also keeps `main` ahead of upstream, which stops `hermes update` from syncing the fork to upstream's unreleased `main`.
