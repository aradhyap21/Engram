-- See the Postgres migration of the same name.
UPDATE edges SET weight = 1.0 WHERE weight <> 1.0;
