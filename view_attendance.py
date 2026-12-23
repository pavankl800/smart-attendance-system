
import sqlite3

conn = sqlite3.connect("attendance.db")
cursor = conn.cursor()

cursor.execute("""
    SELECT usn, date, time, status
    FROM attendance
""")

records = cursor.fetchall()

print("\nATTENDANCE RECORDS")
print("------------------------------")

for record in records:
    print("USN:", record[0])
    print("Date:", record[1])
    print("Time:", record[2])
    print("Status:", record[3])
    print("------------------------------")

conn.close()
