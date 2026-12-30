CREATE TABLE documents (
    doc_id        text PRIMARY KEY,               -- '<tenant>/<id>'
    tenant        text NOT NULL,
    title         text NOT NULL,
    body          text NOT NULL,
    allowed_roles text[] NOT NULL,
    CHECK (doc_id LIKE tenant || '/%')
);
-- Without FULL, an update that touches only allowed_roles would omit a large body from
-- the change event, and the worker would index a placeholder instead of the text.
ALTER TABLE documents REPLICA IDENTITY FULL;
