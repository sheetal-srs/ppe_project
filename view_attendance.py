from db import conn

with conn() as c:
    rows = c.execute("""
        SELECT a.person_id, p.name, a.day, a.first_seen, a.last_seen,
               a.helmet, a.vest
        FROM attendance a LEFT JOIN persons p ON p.person_id = a.person_id
        ORDER BY a.day DESC, a.last_seen DESC
    """).fetchall()

print(f"{'ID':<8}{'Name':<12}{'Day':<12}{'First':<21}{'Last':<21}Helmet Vest")
for r in rows:
    print(f"{r[0]:<8}{str(r[1]):<12}{r[2]:<12}{r[3]:<21}{r[4]:<21}{bool(r[5])!s:<7}{bool(r[6])}")