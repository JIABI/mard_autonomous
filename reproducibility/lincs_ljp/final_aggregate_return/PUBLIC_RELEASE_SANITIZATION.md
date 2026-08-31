# Public-release sanitization

The archived continuation runner originally contained the remote executor's
absolute workspace prefix. In this public release, that single prefix was
replaced by `<REMOTE_HOST_WORKSPACE>` to avoid publishing a personal local
path. No calculation, threshold, aggregate result, artifact binding, access
receipt, or scientific value was changed.

The original runner SHA-256 was:

```text
ca37afe9b4d90db3ad1b7d1c272e038d8b95db8bc7287997f5e73d50312d2d8e
```

The released runner is retained as an execution record. It is not a portable
entry point because the host-side 5.8-GB GCTX input and predecessor state are
not redistributed in this archive. Publication-facing aggregate results can
be inspected directly in `AUTHORIZED_FINAL_AGGREGATE_RETURN.json` and checked
against `final_decision_rule.py`.
