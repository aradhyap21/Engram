-- Versions before 1.0 wrote decayed weights back into edges.weight on every
-- retrieval, so weights shrank each time. Decay is now computed on read and
-- the stored weight is always 1.0.
update public.edges set weight = 1.0 where weight <> 1.0;
