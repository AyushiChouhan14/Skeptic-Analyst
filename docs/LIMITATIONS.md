# Limitations

- The benchmark is synthetic. Each file has one planted cause plus light noise. Real exports are messier, and a result here is not a claim about production data.
- The README score table is empty until you run the live benchmark. `make benchmark` is a scripted smoke test. It checks that the pipeline finishes. It does not measure model quality.
- The optional LLM judge can be wrong. Keyword match is the stable score. When both run, a report counts only if they agree. Spot-check the judge before quoting it.
- The system analyzes one table. It does not join files, talk to a database, or stream new rows.
- Free-tier rate limits will dominate a live 20-dataset run. The LLM wrapper records cost as 0 because those prices move.
- Statistical checks are basic totals, duplicates, outliers, and group sizes. This is not a substitute for a statistician, and it cannot turn a correlation into a cause. The critic is asked to look for confounders. It can still miss them.
- The local sandbox can be bypassed by a determined payload. Use Docker mode (`SANDBOX_MODE=docker`) when you actually need isolation. Do not point the local executor at untrusted code outside this demo.
- Uploaded CSVs are processed on the machine running the app. With a live model, the profile and the sandbox output are sent to that provider. Do not upload sensitive data to a public demo.
- Scripted demo mode writes the narrative from a template. The code execution is real. The sentences are not.
