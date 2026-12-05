# Contributing

Thank you for helping.

- **Bugs**: open an issue with the command, the user, the question and what came back. For a wrong refusal or a leak, say which refusal rule fired (the output names it).
- **Access changes**: any change to `pasearch/acl.py` or `pasearch/pipeline.py` needs a test in `tests/` that shows the case it fixes and that denied text still never reaches the prompt.
- **Data**: synthetic only. No real people, firms, clients, case numbers, addresses or phone numbers.
- **Before sending**: `pip install -r requirements-dev.txt && pytest`.
- **Dependencies**: permissive licences only (Apache-2.0, MIT, BSD). Say which licence in the pull request.

By sending a contribution you agree it is licensed under Apache-2.0, as set out in section 5 of the `LICENSE`.
