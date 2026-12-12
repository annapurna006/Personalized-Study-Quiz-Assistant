"""Review-status constants shared by the whole application."""
PENDING = "Pending"
APPROVED = "Approved"
REVISED = "Revised"
REJECTED = "Rejected"
ALL_STATUSES = [PENDING, APPROVED, REVISED, REJECTED]
FINAL_STATUSES = [APPROVED, REVISED]   # statuses that produce a final learning package

DOC_SYLLABUS = "syllabus"
DOC_MATERIAL = "material"
