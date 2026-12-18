# Northstar Systems — Backup and Recovery Policy
This fictional policy is used for a demonstration knowledge base.

The recovery time objective (RTO) for production databases is 4 hours. The recovery point objective (RPO) is 30 minutes. Incremental backups run every 30 minutes and full backups run every Sunday at 02:00 UTC. Backup objects remain in cold storage for 90 days. Restore drills are performed quarterly. The infrastructure on-call engineer maintains the recovery runbook. Immutable backup storage uses versioning and a dedicated encryption key.
