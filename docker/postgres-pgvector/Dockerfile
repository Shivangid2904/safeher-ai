# SafeHer AI — Milestone 9
# PostGIS + pgvector combined image.
#
# The upstream postgis/postgis:15-3.3 image does not ship pgvector, and the
# upstream pgvector images do not ship PostGIS.  This derivative installs
# pgvector from source on top of the exact PostGIS image the project already
# uses, preserving all existing PostGIS functionality and the data volume.
#
# apt notes (Debian bullseye is EOL):
#   • apt.postgresql.org no longer publishes bullseye-pgdg, so the base
#     image's pgdg.list points at a dead repo.  We repoint it to
#     apt-archive.postgresql.org (PGDG's official archive of EOL releases)
#     which still carries bullseye-pgdg — needed for
#     postgresql-server-dev-15 (headers + PGXS required to compile pgvector).
#   • bullseye-security serves yanked packages, so it is removed; build
#     tools come from bullseye main/updates only.
#
# Rollback: point docker-compose.yml back at `image: postgis/postgis:15-3.3`
# and run `docker compose up -d` — the named volume is untouched.  pgvector
# objects live only in the extension schema and the two M9 tables, which are
# covered by the pre-M9 pg_dump backup.

FROM postgis/postgis:15-3.3

ARG PGVECTOR_VERSION=v0.8.0

RUN rm -f /etc/apt/sources.list.d/pgdg.list \
 && sed -i '/bullseye-security/d' /etc/apt/sources.list \
 && printf '%s\n' \
      'deb [ signed-by=/usr/local/share/keyrings/postgres.gpg.asc ] https://apt-archive.postgresql.org/pub/repos/apt bullseye-pgdg main 15' \
      > /etc/apt/sources.list.d/pgdg-archive.list \
 && apt-get update \
 && apt-get install -y --no-install-recommends \
      build-essential \
      git \
      ca-certificates \
      clang \
      llvm-11 \
      postgresql-server-dev-15 \
 && rm -rf /var/lib/apt/lists/*

RUN git clone --depth 1 --branch ${PGVECTOR_VERSION} https://github.com/pgvector/pgvector.git /tmp/pgvector \
 && cd /tmp/pgvector \
 && make \
 && make install \
 && rm -rf /tmp/pgvector
