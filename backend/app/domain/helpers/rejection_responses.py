"""Rejection response messages for router-level intent filtering.

These are domain constants — they define the system's stance on what
falls inside or outside its operational scope.
"""

REJECTION_RESPONSES: dict[str, str] = {
    'out_of_scope': (
        'This request is outside the scope of the Operations AI Copilot. '
        'I can assist with: ticket classification and prioritisation '
        '(shipment delays, pricing disputes, temperature exceptions, '
        'document requests, customs issues), escalation decisions, '
        'and questions about internal policies, SLAs, and operational '
        'procedures. Please rephrase your question in that context.'
    ),
    'unsafe_input': (
        'This request has been blocked because it does not comply with '
        "the system's security and content policies. If you believe "
        'this is an error, please rephrase your question focusing on '
        'an operational or policy topic.'
    ),
}
