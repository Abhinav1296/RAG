from langchain_core.documents import Document

doc = Document(
    page_content="Employees are entitled to 18 days of paid annual leave per calendar year.",
    metadata={
        "source": "hr_leave_policy_2026.pdf",
        "page": 3,
        "department": "HR",
        "effective_year": 2026,
    },
)

print("Content:", doc.page_content)
print("Metadata:", doc.metadata)
print("Source file:", doc.metadata["source"])