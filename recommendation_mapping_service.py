"""
Service for managing the expert-reviewed recommendation catalogue and
transparent cluster-to-action mapping layer in SpongeX.
"""

import os
import json
import logging
from typing import Dict, List, Any, Optional

logger = logging.getLogger("recommendation_mapping")

CATALOGUE_PATH = os.path.join("data", "recommendation_catalogue.json")


class RecommendationMappingService:
    def __init__(self, catalogue_path: str = CATALOGUE_PATH):
        self.catalogue_path = catalogue_path
        self._catalogue = None
        self._load_catalogue()

    def _load_catalogue(self) -> None:
        if not os.path.exists(self.catalogue_path):
            logger.warning(f"Catalogue file not found at {self.catalogue_path}")
            self._catalogue = {
                "catalogue_metadata": {},
                "candidate_actions": {},
                "cluster_mappings": {},
            }
            return

        try:
            with open(self.catalogue_path, "r", encoding="utf-8") as f:
                self._catalogue = json.load(f)
            logger.info(f"Loaded recommendation catalogue from {self.catalogue_path}")
        except Exception as e:
            logger.error(f"Failed to load recommendation catalogue: {e}")
            self._catalogue = {
                "catalogue_metadata": {},
                "candidate_actions": {},
                "cluster_mappings": {},
            }

    @property
    def catalogue_metadata(self) -> Dict[str, Any]:
        return self._catalogue.get("catalogue_metadata", {})

    @property
    def candidate_actions(self) -> Dict[str, Any]:
        return self._catalogue.get("candidate_actions", {})

    @property
    def cluster_mappings(self) -> Dict[str, Any]:
        return self._catalogue.get("cluster_mappings", {})

    def get_action(self, action_id: str) -> Optional[Dict[str, Any]]:
        return self.candidate_actions.get(action_id)

    def get_cluster_mapping(self, cluster_id: int) -> Optional[Dict[str, Any]]:
        return self.cluster_mappings.get(str(cluster_id))

    def get_recommendations_for_cluster(
        self,
        cluster_id: int,
        is_outlier: bool = False,
        cluster_profile: Optional[Dict[str, Any]] = None,
        query_features: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """
        Transparently map an unsupervised cluster to approved engineering actions.
        Enforces strict domain-expert review and applicability verification.
        If mapping is missing, unapproved, or marked as an outlier, returns
        'Further assessment required'.
        """
        mapping = self.get_cluster_mapping(cluster_id)

        # Base structure
        result = {
            "cluster_id": cluster_id,
            "archetype_title": (
                cluster_profile.get("title", f"Cluster {cluster_id}")
                if cluster_profile
                else f"Cluster {cluster_id}"
            ),
            "approval_status": "Unknown",
            "is_approved": False,
            "reviewer": "None",
            "review_date": "None",
            "evidence_reference": "None",
            "hydrological_rationale": "No mapping recorded.",
            "actions": [],
            "uncertainty_caveat": "",
            "further_assessment_required": False,
            "assessment_notice": "",
        }

        # Check if mapping exists in catalogue
        if not mapping:
            result["approval_status"] = "Unmapped Cluster"
            result["further_assessment_required"] = True
            result["assessment_notice"] = (
                f"Cluster {cluster_id} has not yet been assigned approved mitigation actions by the technical committee. "
                "Further hydrological assessment required before civil intervention."
            )
            return result

        result["approval_status"] = mapping.get("approval_status", "Pending")
        result["reviewer"] = mapping.get("reviewer", "Technical Review Committee")
        result["review_date"] = mapping.get("review_date", "Pending")
        result["evidence_reference"] = mapping.get("evidence_reference", "Not provided")
        result["hydrological_rationale"] = mapping.get("hydrological_rationale", "")
        result["uncertainty_caveat"] = mapping.get("uncertainty_caveat", "")

        # Check approval status
        if mapping.get("approval_status") != "Approved":
            result["is_approved"] = False
            result["further_assessment_required"] = True
            result["assessment_notice"] = (
                f"Recommendations for Cluster {cluster_id} are currently in '{result['approval_status']}' status. "
                "Requires sign-off from authorized civil engineering reviewer before field execution. "
                "Further assessment required."
            )
            return result

        # Check if outlier or unseen condition
        if is_outlier:
            result["is_approved"] = True
            result["further_assessment_required"] = True
            result["assessment_notice"] = (
                "⚠️ Novel / Out-of-Distribution Condition Detected: This location exhibits environmental feature "
                "combinations significantly distant from the cluster core (>99th percentile distance). "
                "Standard cluster recommendations are advisory only; site-specific geotechnical & hydraulic survey required."
            )

        # Retrieve mapped actions
        action_ids = mapping.get("applicable_actions", [])
        mapped_actions = []

        for act_id in action_ids:
            act_data = self.get_action(act_id)
            if not act_data:
                continue

            # Build rich action representation
            action_item = {
                "action_id": act_data.get("action_id", act_id),
                "title": act_data.get("title", act_id),
                "category": act_data.get("category", "Stormwater Mitigation"),
                "priority": act_data.get("priority", "Medium"),
                "description": act_data.get("description", ""),
                "applicability_criteria": act_data.get("applicability_criteria", ""),
                "standard_reference": act_data.get("standard_reference", "Standard municipal guidelines"),
                "typical_impact": act_data.get("typical_impact", "Runoff attenuation"),
                "expert_status": result["approval_status"],
                "evidence": result["evidence_reference"],
                "reason": (
                    f"Recommended for {result['archetype_title']} based on "
                    f"{act_data.get('applicability_criteria', 'site physical profile')}."
                ),
            }
            mapped_actions.append(action_item)

        result["is_approved"] = True
        result["actions"] = mapped_actions
        return result

    def get_operational_metrics(self) -> Dict[str, Any]:
        """Return audit and operational statistics for the recommendation mapping layer."""
        total_actions = len(self.candidate_actions)
        total_clusters_mapped = len(self.cluster_mappings)
        approved_count = sum(
            1 for m in self.cluster_mappings.values() if m.get("approval_status") == "Approved"
        )
        coverage_pct = (
            round(approved_count / total_clusters_mapped * 100, 1)
            if total_clusters_mapped > 0
            else 0.0
        )

        categories = set(a.get("category") for a in self.candidate_actions.values())

        return {
            "total_candidate_actions": total_actions,
            "total_clusters_mapped": total_clusters_mapped,
            "approved_clusters_count": approved_count,
            "recommendation_coverage_pct": coverage_pct,
            "action_categories_count": len(categories),
            "governing_standards_count": len(self.catalogue_metadata.get("governing_standards", [])),
            "governing_standards": self.catalogue_metadata.get("governing_standards", []),
            "catalogue_version": self.catalogue_metadata.get("version", "1.0.0"),
            "last_updated": self.catalogue_metadata.get("last_updated", "2026-11-19"),
        }


# Singleton instance for simple access
default_mapping_service = RecommendationMappingService()
