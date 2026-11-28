# Security

## Reporting a problem

Please do not open a public issue for a security problem. Use **Report a
vulnerability** on the repository's Security tab.

## Keys and tokens

- Keep `GROQ_API_KEY` and `HF_TOKEN` in a local `.env` file, which Git ignores,
  or in Kaggle or GitHub secrets.
- If a key is committed or shared, revoke it with the provider immediately.
  Removing it from Git history is not enough.
