# Security Policy

## Reporting a Vulnerability

If you discover a security vulnerability in Diamond Savant, please email us at security@example.com instead of using the issue tracker. Please include:

1. A description of the vulnerability
2. Steps to reproduce
3. Impact assessment
4. Any proposed fixes (optional)

We take all security reports seriously and will respond within 48 hours to confirm receipt and start investigating.

## Supported Versions

| Version | Supported          |
| ------- | ------------------ |
| 3.0.x   | ✅ Fully supported |
| < 3.0   | ❌ Not supported   |

## Security Best Practices

### API Authentication

- Always set `DS_REQUIRE_AUTH=true` in production
- Use strong JWT secrets (`JWT_SECRET` should be 32+ characters)
- Rotate API keys regularly

### Database Security

- Use strong database credentials
- Store database files securely with restricted file permissions
- Consider using PostgreSQL instead of SQLite for production

### API Keys

- Store API keys in `.env` (never commit to version control)
- Use the provided `.env.example` as a template
- Rotate API keys periodically
- Use `.gitignore` to prevent accidental commits

### Environment Variables

Required for production:

- `ODDS_API_KEY` - Keep confidential
- `SPORTSGAMEODDS_API_KEY` - Keep confidential
- `JWT_SECRET` - Use a strong, random value
- `DS_REQUIRE_AUTH` - Set to `true`

## Dependency Security

We regularly audit dependencies for vulnerabilities. To check your local installation:

```bash
pip install safety
safety check
```

## Disclosure Timeline

We follow responsible disclosure principles:

1. Report received and acknowledged
2. Investigation and fix development (3-7 days)
3. Public disclosure only after a patch is released
4. Credit given to reporter (if desired)

Thank you for helping keep Diamond Savant secure!
