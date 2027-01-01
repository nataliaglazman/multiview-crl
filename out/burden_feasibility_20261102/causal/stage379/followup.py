"""Run the two labeled follow-ups in sequence, one GPU job at a time."""
import matched
import regrade
import locations

if __name__=="__main__":
    matched.main()
    regrade.main()
    locations.analyze()
