---
name: vehicle-records
description: Reading vehicle registration (Vahan) and traffic challan tables - how they are named, how a vehicle is identified, and how their dates and statuses are stored
---

# Vehicle registration and challan records

Use this when a rule is about vehicles: registration, fitness, blacklisting, permits, tax or challans. It says how
these tables are usually laid out. It names no table for certain: look every table and column up in the datasource
first, and use only what you find there.

1. Where to look. Registration data is in the schema whose name ends in vahan, challans in the one ending in challan,
   driving licences in the one ending in sarathi. In the registration schema a table whose name starts with vt_ holds
   the current records and its vh_ twin holds the history; code tables start with vm_. Test the current records
   unless the rule asks for history.
2. The vehicle. The registration number is not stored in the clear: each table carries a hash of it. Look for the
   hash column in every table you use (its name differs between the registration tables and the challan tables) and
   join on it. Report the hash as the record's id. Never try to recover a registration number.
3. State and office. The registration tables carry a state code and a registering-office code, under the same two
   column names in every table. When a rule says to match on the office as well, join two registration tables on
   those two same-named columns together with the vehicle, and on nothing else. The fitness table also has columns
   for the officers who did the check; their names look like office codes but they hold officer codes (several
   hundred different values, where there are only some tens of offices). Never use them as the office. The challan
   tables carry codes too, but theirs say where the challan was issued, not where the vehicle is registered: match a
   challan to a registration record on the vehicle alone, unless the rule asks for the same office.
4. Dates. Every column is text. Dates are written year first (YYYY-MM-DD HH:MM:SS), so two dates compare correctly as
   text, but some are blank. Blank means an empty string, not NULL: an empty string sorts before every date, so a
   comparison against it is silently true or false. Leave out the records where a date the rule compares is blank
   (column <> ''), and say so in the caveats.
5. A vehicle can have several entries in a table (several complaints, several fitness checks, several challans). So
   count both: the records that break the rule, and the different vehicles they belong to. Count each record once.
   A join repeats a record for every matching entry on the other side, so counting rows counts it several times:
   where the record has an id of its own (a challan has), the count must be of its different ids, written as a
   distinct count on that id column in the query itself, not as a count of rows. Where it has none (a fitness
   check), count rows and say in the caveats that a record is counted once per matching entry. A caveat must
   describe what the query really does.
6. Challans. One table holds the challans, another their payment status (linked by the challan's id), another the
   challans sent to court. Look up the values the status column really holds before filtering on it: do not assume
   "paid" and "unpaid". A challan that has an active entry in the court table is under litigation, whatever its
   payment status: classify it as in court first, then as paid or unpaid.
7. Pending for long. A challan is pending for long when it is unpaid, not in court, and was issued more than 180
   days before today. Use another number of days only when the request gives one. Dates are text, so for day
   arithmetic turn the date part (the first ten characters) into a date first. Report the number of days used.
