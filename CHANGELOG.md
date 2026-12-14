Changelog

# 0.40.0
* Behaviour change: with the changes to local_join() and to batched=True below, PostgreSQL can now run the queries of get() and local_join() with parallel workers by default. The rows of a query without ORDER BY can therefore come back in a different order than with the previous versions, and in a different order from one call to the next. In particular the output of local_join() is not in the order of the uploaded arrays, and the results of two separate get() calls are not row-aligned, unless the queries have an ORDER BY
* local_join() should now be called without the table name, as local_join(query, arrays, names), with the query referring to the uploaded table as {myTable}, e.g. local_join('select * from {myTable} ...', (x, y), ('x', 'y')). The data is then uploaded into an uncommitted unlogged table with a random name rather than a temporary one, so PostgreSQL can scan it with parallel workers (e.g. parallel nested loops over the uploaded rows). A temporary table is still used if you cannot create tables in the current schema or the connection is in the autocommit mode. The previous local_join(query, tableName, arrays, names) still works as before (a temporary table of that name), but is deprecated and emits a DeprecationWarning
* upload() accepts unlogged=True
* get() and local_join() with batched=True now stream the results in chunks (libpq chunked rows mode) rather than through a server-side cursor, if the client has libpq 17 or newer. The memory use is the same, but PostgreSQL plans the query as an ordinary one and can use parallel workers. Statements that a server-side cursor rejects, such as EXPLAIN or SHOW, therefore now work with batched=True. This uses psycopg's Cursor.stream(), which psycopg documents as experimental. With older libpq, or with sqlutilpy.sqlutil.config.stream = False, the server-side cursor is still used

# 0.31.0
* local_join() accepts the batched option of get(). With batched=False the result is fetched with a client-side cursor, which lets PostgreSQL use parallel query plans (the uploaded temporary table itself is still scanned only by the leader process)
* The default of the batched option of get() and local_join() can now be changed for the whole session with sqlutilpy.sqlutil.config.batched (True by default, so nothing changes unless you set it). The batched argument now defaults to None, meaning the value of config.batched
* get() and local_join() now request the PostgreSQL results in the binary format rather than as text, which is faster on both the server and the client. This is controlled by sqlutilpy.sqlutil.config.binary (True by default). It applies to the server-side cursors (batched=True) and to the queries of get(batched=False). execute(), upload(), preamb and getCursor(named=False) keep using text, so strings with several statements still work there. The values returned by get() are unchanged, except for float4[] array columns, whose elements are now the exact float32 values (e.g. 1.100000023841858 instead of 1.1)

# 0.30.0
* All the options of get(), execute(), upload(), local_join(), getConnection() and getCursor() are now keyword-only and listed in the same order in every function (db, driver, user, password, host, port, conn, preamb, timeout, then the function specific options). Only the query/parameters and the table name/arrays/column names can be given positionally. This stops the argument order changes between releases (e.g. the port argument added in 0.28.0 before conn in execute() and upload()) from silently shifting positional arguments
* get() and getCursor() accept again the notNamed option removed in 0.27.0, as a deprecated alias of batched=not notNamed / named=not notNamed. It emits a DeprecationWarning and will be removed in a future release

# 0.29.0
* get() with duckdb: fix the null replacement in narrow and unsigned integer columns (tinyint, utinyint, uinteger, ubigint) with numpy<2, where intNullVal was silently wrapped (e.g. -9999 became -15 in a tinyint column) instead of the column being widened to int64
* This is the last release supporting numpy<2
* An unknown driver name now raises SqlUtilException from get(), execute(), upload(), local_join(), getConnection() and getCursor() before any connection is attempted (it was added in 0.28.0)

# 0.28.0
* upload(): strings containing the delimiter, backslashes, newlines, tabs or carriage returns are now escaped and survive the upload unchanged
* upload(): numpy bytes arrays (dtype S) are now decoded as utf-8 and uploaded as strings, rather than being stored as the b'...' python literals
* get(): intNullVal=None keeps the nulls in integer columns as None (the column is returned as an object array) instead of failing
* get(): statements that do not return a result set no longer fail with sqlite3/duckdb
* get(): use a unique server-side cursor name so that several batched queries can be run over the same connection
* get() with duckdb now uses the much faster fetchnumpy() interface. As a result the integer/float columns keep the width of the database type (e.g. int -> int32, float -> float32, rather than always int64/float64), dates, timestamps with time zone and intervals are returned as datetime64/timedelta64, decimals and hugeints as float64, blobs as object arrays of bytearrays, and list columns are now supported
* add the port argument to execute() and upload()
* upload(): analyze is now run inside the try block, so a failure there rolls back the transaction
* fix the strLength docstring (strings are not truncated, the allocated length is extended as needed)
* packaging: remove numpydoc and a duplicate numpy from the dependencies; the readthedocs build uses docs/requirements.txt and python 3.12

# 0.27.0
* Introduce the non-batched mode with batched=False that allows (at the cost of more memory use) using the parallel PostgreSQL plans, which can speed up queries by a factor of few
* remove the notNamed option of sqlutil.get
* refactor the threading for converting data, to use the threadpool
* I added more tests when strings are read, so hopefully the truncation into 20 characters should be more rare now.

# 0.26.0
* Preserve uppercase columns when ingestng data
* Remove obsolet numpy functionality

# 0.25.0
* Allow querying timestamp with timezone types
* Allow sqlutilpy.connect() to the duckdb db

# 0.24.0
* In the case sqlutilpy.get() returns no rows and asDict=True, the column names will still be there

# 0.23.0
* Switch to psycopg (i.e. third version of psycopg)
* Make the code compatible with numpy 2.0

# 0.22.0
* This version migrated to pyproject.toml

# 0.21.0
* Allow uploading int8 columns
* Allow uploading data where some columns have arrays

# 0.20.0

* Increase default string length in local_join
* add intNullVal option to local_join
