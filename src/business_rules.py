def risk_level(

    probability

):

    if probability < 0.30:

        return "Low"

    elif probability < 0.70:

        return "Medium"

    return "High"

def recommendation(

    probability

):

    if probability < 0.30:

        return "Approve"

    elif probability < 0.70:

        return "Manual Review"

    return "Reject"

