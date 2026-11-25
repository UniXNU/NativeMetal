//! Host automated verification harness enforcing Contract 7's 7+1 honest result classes.

use native_metal_schema::TestResultClass;

#[derive(Debug, Default, Clone, PartialEq, Eq)]
pub struct TierSummary {
    pub pass: u32,
    pub pixel_mismatch: u32,
    pub sync_mismatch: u32,
    pub missing: u32,
    pub unsupported: u32,
    pub fault: u32,
    pub hang: u32,
    pub requires_fixture: u32,
    pub not_tested: u32,
}

impl TierSummary {
    pub fn record(&mut self, class: TestResultClass) {
        match class {
            TestResultClass::Pass => self.pass += 1,
            TestResultClass::PixelMismatch => self.pixel_mismatch += 1,
            TestResultClass::SyncMismatch => self.sync_mismatch += 1,
            TestResultClass::Missing => self.missing += 1,
            TestResultClass::Unsupported => self.unsupported += 1,
            TestResultClass::Fault => self.fault += 1,
            TestResultClass::Hang => self.hang += 1,
            TestResultClass::RequiresFixture => self.requires_fixture += 1,
            TestResultClass::NotTested => self.not_tested += 1,
        }
    }

    pub const fn total(&self) -> u32 {
        self.pass
            + self.pixel_mismatch
            + self.sync_mismatch
            + self.missing
            + self.unsupported
            + self.fault
            + self.hang
            + self.requires_fixture
            + self.not_tested
    }

    pub const fn all_passed(&self) -> bool {
        self.total() > 0 && self.pass == self.total()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn non_pass_classes_never_count_as_pass() {
        let mut s = TierSummary::default();
        s.record(TestResultClass::Pass);
        s.record(TestResultClass::Unsupported);
        s.record(TestResultClass::RequiresFixture);
        assert_eq!(s.pass, 1);
        assert_eq!(s.total(), 3);
        assert!(!s.all_passed());
    }
}
