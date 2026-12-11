import sqlite3

conn = sqlite3.connect('emissions.db')
conn.execute("UPDATE users SET role='admin' WHERE username='lakshmi'")
conn.commit()

row = conn.execute("SELECT id, username, role FROM users WHERE username='lakshmi'").fetchone()
print(row)

conn.close()