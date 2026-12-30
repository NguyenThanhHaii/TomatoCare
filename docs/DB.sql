-- Run once as project administrator, in the target database.
BEGIN;
CREATE ROLE tc_app LOGIN NOSUPERUSER NOCREATEDB NOCREATEROLE NOINHERIT NOREPLICATION NOBYPASSRLS;
GRANT CONNECT ON DATABASE postgres TO tc_app;
CREATE SCHEMA tomatocare;
REVOKE ALL ON SCHEMA tomatocare FROM PUBLIC;
GRANT USAGE, CREATE ON SCHEMA tomatocare TO tc_app;
ALTER ROLE tc_app IN DATABASE postgres SET search_path = tomatocare;
COMMIT;
-- Set a unique password separately with psql: \password tc_app
-- After app startup, check for exactly seven tables owned by tc_app:
-- SELECT tablename, tableowner FROM pg_tables WHERE schemaname='tomatocare';
