-- PostgreSQL initialization script
-- Creates the database and user if running outside Docker

-- Enable UUID extension
CREATE EXTENSION IF NOT EXISTS "uuid-ossp";
CREATE EXTENSION IF NOT EXISTS "pg_trgm";   -- for text similarity search

-- Create MLflow schema (mlflow uses public by default)
-- All application tables are created via Alembic migrations

-- Grant privileges
GRANT ALL PRIVILEGES ON DATABASE ragdb TO raguser;
GRANT ALL ON SCHEMA public TO raguser;

-- Seed system user (inserted after migrations via alembic, so this is a no-op placeholder)
-- The system user is seeded at application startup via app/database/base.py
