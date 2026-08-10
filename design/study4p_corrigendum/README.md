# Study 4P governance-corrigendum replay

The public repository retains the corrigendum engine and its scientific audit
outputs, but does not distribute the internal execution transcript used to
establish historical ordering. The evidence custodian must supply that file
explicitly:

```bash
export OPAL_STUDY4P_TRANSCRIPT=/path/to/custodian/STUDY4P_EXECUTION_TRANSCRIPT_20260726.txt
python design/study4p_corrigendum/corrigendum.py
```

If the environment variable is absent or the file is unreadable, the replay
stops with a clear error before writing a replacement transcript. The engine
does not download the transcript and does not embed a private machine path.

The execution-order audit, evidence-role supersession and corrigendum seal
remain in the repository as the scientific provenance records. Replaying the
engine is optional and requires the custodian copy plus the protected
historical outputs named in the module.
